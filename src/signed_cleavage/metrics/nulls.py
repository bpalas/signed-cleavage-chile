"""
metrics/nulls.py
================
Muestreo nulo estratificado por grado (peer review 2026-11-22, M1/M2).

Todo núcleo definido en el plano (grado, pureza) favorece a los nodos de grado
alto; comparar contra conjuntos aleatorios uniformes exagera cualquier
diferencia. Estos helpers sortean conjuntos que reproducen la distribución por
decil de grado de un conjunto de referencia.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def degree_deciles(pool_degree: pd.Series, n_bins: int = 10) -> pd.Series:
    """Decil de grado (0..n_bins-1) de cada nodo del pool (empates por orden)."""
    return pd.qcut(pool_degree.rank(method="first"), n_bins, labels=False)


def degree_stratified_sample(pool_degree: pd.Series, ref_nodes, rng,
                             n_bins: int = 10) -> set:
    """
    Un conjunto aleatorio del pool con la misma composición por decil de grado
    que ref_nodes (nodos de ref fuera del pool se ignoran).
    """
    dec = degree_deciles(pool_degree, n_bins)
    by_dec = {d: dec.index[dec == d].to_numpy() for d in range(n_bins)}
    need = dec.loc[[n for n in ref_nodes if n in dec.index]].value_counts()
    s = set()
    for d, c in need.items():
        s.update(rng.choice(by_dec[d], size=min(c, len(by_dec[d])), replace=False))
    return s


def signed_rewire(A, rng: np.random.Generator, n_swap_mult: int = 10):
    """
    Signed degree-preserving rewiring (robustness null of Cl1, Cap. 3 §met-cl1).

    Double-edge swaps inside each sign layer: (a,b),(c,d) -> (a,d),(c,b), both
    edges of the same sign. Each node keeps its positive degree k+ and negative
    degree k-; swaps that would create a self-loop or an edge already present
    (in either layer) are rejected, so the result stays a simple signed graph.
    Attempts per layer: n_swap_mult * (edges in that layer).

    A : symmetric signed adjacency (scipy.sparse or dense), entries in {-1,0,+1}.
    Returns a csr_matrix with the same shape.
    """
    from scipy.sparse import coo_matrix, csr_matrix, triu

    C = triu(csr_matrix(A), k=1).tocoo()
    n = C.shape[0]
    present = {(int(i), int(j)) for i, j in zip(C.row, C.col)}
    layers = {s: [(int(i), int(j)) for i, j, v in zip(C.row, C.col, C.data) if np.sign(v) == s]
              for s in (1, -1)}

    def key(u, v):
        return (u, v) if u < v else (v, u)

    for s, E in layers.items():
        m = len(E)
        if m < 2:
            continue
        for _ in range(n_swap_mult * m):
            e1, e2 = rng.integers(m, size=2)
            if e1 == e2:
                continue
            a, b = E[e1]
            c, d = E[e2]
            if rng.random() < 0.5:
                c, d = d, c
            if a == d or c == b:
                continue
            k1, k2 = key(a, d), key(c, b)
            if k1 in present or k2 in present or k1 == k2:
                continue
            present.discard(key(a, b))
            present.discard(key(c, d))
            present.add(k1)
            present.add(k2)
            E[e1], E[e2] = k1, k2

    rows, cols, vals = [], [], []
    for s, E in layers.items():
        for i, j in E:
            rows += [i, j]
            cols += [j, i]
            vals += [float(s), float(s)]
    return coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
