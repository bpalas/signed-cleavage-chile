"""
detectors/pcd.py
================
Polarized Community Discovery — Aronsson & Chehreghani (2025).

Implementación con búsqueda local eficiente sobre matrices dispersas.
Función objetivo regularizada:
    f = (N_intra⁺ - N_intra⁻) + α(N_inter⁻ - N_inter⁺) - β·Σ|S_m|²

Convention (see maths/derivaciones.md, D1 and D14): every N counts each
undirected edge ONCE (pairs i<j), and only edges between assigned nodes
(x_i != 0, x_j != 0) enter the counts. The local search and the selection
across restarts optimise exactly this same f.

The sparse version keeps M = A·X up to date incrementally, which reduces the
cost per sweep from O(n²) to O(nnz(A)).

History: up to Nov 2026 the local search used M = 2·A·X without doubling the
size penalty, i.e. it maximised 2·pol - β·Σ|S_m|² while restarts were ranked
with pol - β·Σ|S_m|². Fixed here; results depending on PCD must be re-run.

Referencia: Aronsson & Chehreghani, "Polarized Community Discovery
in Signed Networks", NeurIPS 2025. arXiv:2502.02197
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from scipy.sparse import issparse, csr_matrix, diags
from scipy.sparse.linalg import eigsh


# ---- Tipos de resultado ---------------------------------------------------- #

@dataclass
class PCDResult:
    """Resultado de la detección de comunidades polarizadas."""
    partition:  dict[str, int]   # nodo → bloque (1, 2, ..., k) | 0 = neutral
    x:          np.ndarray       # vector {-1, 0, +1}^n (B1→+1, B2→-1, N→0)
    nodes:      list[str]        # nodos en el mismo orden que x
    objective:  float            # valor de f al terminar
    n_iter:     int              # iteraciones hasta convergencia
    n_restarts: int              # reinicios realizados
    params:     dict = field(default_factory=dict)

    @property
    def block1(self) -> set[str]:
        return {n for n, l in self.partition.items() if l == 1}

    @property
    def block2(self) -> set[str]:
        return {n for n, l in self.partition.items() if l == 2}

    @property
    def neutrals(self) -> set[str]:
        return {n for n, l in self.partition.items() if l == 0}

    def summary(self) -> None:
        print(f"\n=== PCD Result ===")
        print(f"  Bloque 1  : {len(self.block1):4d} nodos")
        print(f"  Bloque 2  : {len(self.block2):4d} nodos")
        print(f"  Neutrales : {len(self.neutrals):4d} nodos")
        print(f"  Objetivo f: {self.objective:.4f}")
        print(f"  Converge  : iter {self.n_iter} (restart {self.n_restarts})")


# ---- Función principal ----------------------------------------------------- #

def run_pcd(
    A: np.ndarray | csr_matrix,
    nodes: list[str],
    k: int = 2,
    alpha: float = 1.0,
    beta: float = 0.01,
    n_restarts: int = 5,
    max_iter: int = 50,
    seed: int = 42,
    init_x: np.ndarray | None = None,
) -> PCDResult:
    """
    Ejecuta PCD con búsqueda local eficiente (sparse-aware).

    Parameters
    ----------
    A : np.ndarray | csr_matrix
        Matriz de adyacencia signada (n × n), simétrica.
    nodes : list[str]
        Nombres de los nodos en el mismo orden que las filas de A.
    k : int
        Número de bloques polarizados (sin contar neutrales).
    alpha : float
        Peso del antagonismo inter-bloque. Default 1/(k-1) para k=2 → 1.0.
    beta : float
        Regularización por tamaño (penaliza asimetría).
        Aumentar → clusters más balanceados.
        Disminuir → más nodos neutrales.
    n_restarts : int
        Reinicios aleatorios; se retiene el mejor resultado.
    max_iter : int
        Máximo de iteraciones por reinicio.
    seed : int
        Semilla base para reproducibilidad.
    init_x : array {-1, 0, +1}^n, opcional
        Si se entrega (p. ej. sgn(v₁)), se corre UN reinicio adicional que parte
        de esa asignación (+1 → bloque 1, −1 → bloque 2, 0 → neutral), después
        de los ``n_restarts`` aleatorios y con su propio generador, de modo que
        los reinicios aleatorios son idénticos a los de la llamada sin
        ``init_x``. Solo reemplaza al mejor aleatorio si su f es estrictamente
        mayor. Con ``init_x=None`` (default) el comportamiento no cambia. Solo
        para k=2.

    Returns
    -------
    PCDResult
    """
    # Asegurar formato sparse CSR para eficiencia
    if not issparse(A):
        A_s = csr_matrix(A)
    else:
        A_s = A.tocsr()
    A_s = A_s.astype(float)              # copy: the caller's matrix is untouched
    A_s.sum_duplicates()                 # row update needs unique indices
    # Self-loops are not edges of f (pairs i<j) and would make M[i] depend on
    # x_i, desynchronising the search from f. Drop them.
    if A_s.diagonal().any():
        A_s = (A_s - diags(A_s.diagonal())).tocsr()
    A_s.eliminate_zeros()
    if A_s.shape[0] != A_s.shape[1] or A_s.shape[0] != len(nodes):
        raise ValueError("run_pcd: A must be square with one row per node")
    if (A_s != A_s.T).nnz:
        raise ValueError("run_pcd: A must be symmetric (undirected signed graph)")
    if n_restarts < 1 or max_iter < 1:
        raise ValueError("run_pcd: n_restarts and max_iter must be >= 1")
    if init_x is not None:
        init_x = np.asarray(init_x)
        if k != 2 or init_x.shape != (len(nodes),) or not np.isin(init_x, (-1, 0, 1)).all():
            raise ValueError("run_pcd: init_x must be a {-1,0,+1} vector of length n (k=2)")

    n = len(nodes)
    rng = np.random.default_rng(seed)

    best_x = None
    best_obj = -np.inf
    best_iter = 0
    best_restart = 0

    for restart in range(n_restarts):
        x_int, obj, n_it = _local_search_sparse(
            A_s, n, k=k, alpha=alpha, beta=beta,
            max_iter=max_iter,
            rng=np.random.default_rng(rng.integers(0, 2**31))
        )
        if obj > best_obj:
            best_obj = obj
            best_x = x_int.copy()
            best_iter = n_it
            best_restart = restart

    if init_x is not None:
        x0 = np.where(init_x == 1, 1, np.where(init_x == -1, 2, 0))
        x_int, obj, n_it = _local_search_sparse(
            A_s, n, k=k, alpha=alpha, beta=beta, max_iter=max_iter,
            rng=np.random.default_rng([seed, 1]), x0=x0,
        )
        if obj > best_obj:
            best_obj = obj
            best_x = x_int.copy()
            best_iter = n_it
            best_restart = n_restarts      # el reinicio inicializado

    # Mapear {0, 1, 2} → {0, +1, -1}
    x_final = np.zeros(n, dtype=int)
    x_final[best_x == 1] = +1
    x_final[best_x == 2] = -1

    partition = {nodes[i]: int(best_x[i]) for i in range(n)}

    return PCDResult(
        partition=partition,
        x=x_final,
        nodes=nodes,
        objective=best_obj,
        n_iter=best_iter,
        n_restarts=best_restart + 1,
        params=dict(k=k, alpha=alpha, beta=beta,
                    n_restarts=n_restarts, max_iter=max_iter,
                    **({"init_x": True} if init_x is not None else {})),
    )


# ---- Motor de búsqueda local (sparse) -------------------------------------- #

def pcd_blocks(A, nodes: list[str], **kwargs) -> np.ndarray:
    """Corre PCD sin imprimir y devuelve la asignación x en {-1, 0, +1} (int)."""
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        return np.asarray(run_pcd(A, nodes, **kwargs).x, dtype=int)


def _local_gains(
    M: np.ndarray,
    sizes: np.ndarray,
    i: int,
    orig: int,
    k: int,
    alpha: float,
    beta: float,
) -> np.ndarray:
    """
    Exact change in f when node i moves from neutral to block c, for every c.

    G[c] = f(x with x_i = c) - f(x with x_i = 0), with G[0] = 0, where
        M = A·X (NOT 2·A·X): M[i, m] = Σ_j A_ij · 1{x_j = m+1}
        Δpol_c = M[i,c] - α Σ_{m≠c} M[i,m] = (1+α) M[i,c] - α η_i
        Δreg_c = β[(s_c + 1)² - s_c²]       = β (2 s_c + 1)
    and s_c is the size of block c excluding i. Since A_ii = 0, M[i] does not
    depend on x_i, so this is valid whatever i's current block is.
    """
    eta_i = M[i].sum()
    G = np.zeros(k + 1)
    for m_idx in range(k):
        c = m_idx + 1
        s_c = sizes[m_idx] - (1 if orig == c else 0)
        G[c] = (1 + alpha) * M[i, m_idx] - alpha * eta_i - beta * (2 * s_c + 1)
    return G


def _local_search_sparse(
    A_s: csr_matrix,
    n: int,
    k: int,
    alpha: float,
    beta: float,
    max_iter: int,
    rng: np.random.Generator,
    x0: np.ndarray | None = None,
) -> tuple[np.ndarray, float, int]:
    """
    Best-response local search with incremental M = A·X.
    Cost per sweep: O(nnz(A) + n·k).

    Each move maximises the exact gain of `_compute_objective`, so f never
    decreases and the returned x is a local optimum of the same f used to
    rank restarts in `run_pcd`.

    Ref: Algorithm 3 of Aronsson & Chehreghani (2025).
    """
    # Random initialisation in {0, 1, ..., k}, unless x0 is given
    if x0 is None:
        x = rng.integers(0, k + 1, size=n)   # 0 = neutral, 1..k = blocks
    else:
        x = np.asarray(x0, dtype=int).copy()

    X = np.zeros((n, k), dtype=float)
    for m in range(k):
        X[:, m] = (x == (m + 1)).astype(float)
    M = np.asarray(A_s @ X)              # shape (n, k)
    sizes = np.array([(x == (m + 1)).sum() for m in range(k)], dtype=float)

    # A is symmetric, so column i equals row i: read the neighbours of i
    # straight from the CSR arrays and update M only at those rows. Each move
    # then costs O(deg(i)) instead of O(n) (dense column) plus slicing.
    indptr, indices, data = A_s.indptr, A_s.indices, A_s.data

    for it in range(max_iter):
        changed = False
        order = rng.permutation(n)

        for i in order:
            orig = int(x[i])
            G = _local_gains(M, sizes, i, orig, k, alpha, beta)
            best_c = int(np.argmax(G))

            # Move only on strict improvement (avoids cycling on ties)
            if best_c != orig and G[best_c] > G[orig] + 1e-12:
                lo, hi = indptr[i], indptr[i + 1]
                nbr, w = indices[lo:hi], data[lo:hi]
                if orig > 0:
                    M[nbr, orig - 1] -= w
                    sizes[orig - 1] -= 1
                if best_c > 0:
                    M[nbr, best_c - 1] += w
                    sizes[best_c - 1] += 1
                x[i] = best_c
                changed = True

        if not changed:
            break

    obj = _compute_objective(A_s, x, k, alpha, beta)
    return x, obj, it + 1


def _compute_objective(
    A_s: csr_matrix,
    x: np.ndarray,
    k: int,
    alpha: float,
    beta: float,
) -> float:
    """
    f = (N_intra⁺ - N_intra⁻) + α(N_inter⁻ - N_inter⁺) - β·Σ|S_m|²

    Single-count convention: each undirected edge (i<j) counts once and only
    edges with both endpoints assigned (x != 0) enter the N terms.
    """
    x = np.asarray(x)
    C = A_s.tocoo()
    keep = (C.row < C.col) & (x[C.row] != 0) & (x[C.col] != 0)
    xi, xj, v = x[C.row[keep]], x[C.col[keep]], C.data[keep]
    intra = xi == xj
    pos = v > 0
    n_ip = v[intra & pos].sum()
    n_in = np.abs(v[intra & ~pos]).sum()
    n_ep = v[~intra & pos].sum()
    n_en = np.abs(v[~intra & ~pos]).sum()

    pol = (n_ip - n_in) + alpha * (n_en - n_ep)
    reg = beta * sum((x == m).sum() ** 2 for m in range(1, k + 1))
    return float(pol - reg)


# ---- Utilidad: eigensign --------------------------------------------------- #

def run_eigensign(
    A: np.ndarray | csr_matrix,
    nodes: list[str],
    n_tau: int = 100,
    min_block_size: int = 5,
    seed: int = 42,
) -> PCDResult:
    """
    Variante espectral: asigna según eigenvector principal con umbral τ óptimo.
    Más rápido que la búsqueda local; útil como inicialización o benchmark.
    """
    if not issparse(A):
        A_s = csr_matrix(A)
    else:
        A_s = A.tocsr()

    n = len(nodes)

    # Eigenvector principal: 'LA' (mayor eigenvalor ALGEBRAICO) = eje de
    # polarización que maximiza x^T A x. No 'LM' (mayor magnitud), que con
    # |λ_min| > λ_max devolvería el modo heterofílico. Ver verify_eigenvector.py.
    try:
        _, vecs = eigsh(A_s.astype(float), k=1, which='LA',
                        v0=np.ones(n) / np.sqrt(n), tol=1e-3)
        v1 = vecs[:, 0]
    except Exception:
        vals, vecs = np.linalg.eigh(A_s.toarray())
        v1 = vecs[:, -1]

    # Normalizar
    v1 = v1 / (np.linalg.norm(v1) + 1e-12)
    abs_v1 = np.abs(v1)

    # Barrido de τ
    taus = np.linspace(0, abs_v1.max(), n_tau)
    best_x, best_pol, best_obj = None, -np.inf, -np.inf

    for tau in taus:
        x_try = np.zeros(n, dtype=int)
        mask = abs_v1 >= tau
        x_try[mask] = np.sign(v1[mask]).astype(int)

        # Fix: descartar particiones degeneradas (bloques demasiado pequeños)
        n_pos = int((x_try == 1).sum())
        n_neg = int((x_try == -1).sum())
        if n_pos < min_block_size or n_neg < min_block_size:
            continue

        pol = float(x_try @ (A_s @ x_try))
        denom = np.sum(x_try ** 2)
        pol = pol / denom if denom > 1e-9 else 0.0
        if pol > best_pol:
            best_pol = pol
            best_x = x_try.copy()

    # Convertir {-1,0,+1} → partición {0,1,2}
    part_int = np.zeros(n, dtype=int)
    part_int[best_x == 1] = 1
    part_int[best_x == -1] = 2

    partition = {nodes[i]: int(part_int[i]) for i in range(n)}

    return PCDResult(
        partition=partition,
        x=best_x,
        nodes=nodes,
        objective=best_pol,
        n_iter=1,
        n_restarts=1,
        params=dict(method="eigensign", n_tau=n_tau),
    )
