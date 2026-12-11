"""
detectors/minfrust.py
=====================
Bipartición de mínima frustración (correlation clustering con k = 2, todos los
nodos asignados), por búsqueda local con reinicios.

Es un detector de la familia de FAULTANA (Fraxanet et al., 2024), que también
busca la bipartición de mínima frustración sin nodos neutrales, pero NO es la
implementación de FAULTANA (cuyo código no está disponible; ver faultana.py).
Se usa como cuarto detector de contraste para el núcleo organizador.

Algoritmo: desde la bipartición del eigenvector dominante y desde n_restarts
asignaciones aleatorias, se invierte repetidamente el nodo con contribución
p(i) = x_i (A x)_i más negativa (invertirlo aumenta x^T A x en -4 p(i) > 0)
hasta que ningún nodo tenga p(i) < 0 (óptimo local: ningún nodo mejora
cambiándose de bloque). Se retiene la solución con mayor x^T A x, es decir,
menor frustración.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix, diags, issparse
from scipy.sparse.linalg import eigsh


@dataclass
class MinFrustResult:
    x: np.ndarray          # {-1, +1}
    nodes: list
    frustration: float     # fracción de aristas que contradicen x


def _local_search(A: csr_matrix, x: np.ndarray, max_iter: int) -> np.ndarray:
    x = x.astype(float).copy()
    Ax = A @ x
    for _ in range(max_iter):
        p = x * Ax
        i = int(np.argmin(p))
        if p[i] >= -1e-9:  # tolerancia: Ax se actualiza en coma flotante
            break
        # invertir x_i: Ax cambia en -2 x_i A[:, i]; A simétrica ⇒ columna i =
        # fila i, que se lee directo de los arreglos CSR (solo los vecinos).
        lo, hi = A.indptr[i], A.indptr[i + 1]
        Ax[A.indices[lo:hi]] -= 2 * x[i] * A.data[lo:hi]
        x[i] = -x[i]
    return x


def frustration(A, x) -> float:
    C = (A if issparse(A) else csr_matrix(A)).tocoo()
    m = C.row < C.col
    viol = np.where(x[C.row[m]] == x[C.col[m]], C.data[m] < 0, C.data[m] > 0)
    return float(viol.mean()) if m.sum() else float("nan")


def run_minfrust(A, nodes: list, n_restarts: int = 10, max_iter: int = 100_000,
                 seed: int = 42) -> MinFrustResult:
    A = (A if issparse(A) else csr_matrix(A)).astype(float).tocsr()
    A.sum_duplicates()  # la actualización por fila asume índices únicos
    # Los lazos no son aristas de la frustración (pares i<j) y sumarían una
    # constante A_ii a p(i), alterando el criterio de inversión: se eliminan.
    if A.diagonal().any():
        A = (A - diags(A.diagonal())).tocsr()
    A.eliminate_zeros()
    if (A != A.T).nnz:
        raise ValueError("run_minfrust: A must be symmetric")
    if n_restarts < 0 or max_iter < 1:
        raise ValueError("run_minfrust: n_restarts >= 0 and max_iter >= 1")
    n = A.shape[0]
    rng = np.random.default_rng(seed)
    starts = []
    try:
        _, v = eigsh(A, k=1, which="LA", v0=np.ones(n) / np.sqrt(n))
        x0 = np.sign(v[:, 0]); x0[x0 == 0] = 1
        starts.append(x0)
    except Exception:
        pass
    starts += [rng.choice([-1.0, 1.0], size=n) for _ in range(n_restarts)]
    best, best_q = None, -np.inf
    for s in starts:
        x = _local_search(A, s, max_iter)
        q = float(x @ (A @ x))
        if q > best_q:
            best, best_q = x, q
    if best is None:
        raise ValueError("run_minfrust: no starting point (n_restarts=0 and eigsh failed)")
    best = best.astype(int)
    return MinFrustResult(x=best, nodes=list(nodes), frustration=frustration(A, best))
