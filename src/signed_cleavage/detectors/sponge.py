"""
detectors/sponge.py
===================
SPONGE — Cucuringu et al. (2019), "SPONGE: A generalized eigenproblem for
clustering signed networks" (AISTATS).

Con A = A⁺ − A⁻ y D⁺/D⁻ las matrices de grado de A⁺/A⁻, la variante simétrica
(SPONGE_sym, la que el paper recomienda para grados heterogéneos) usa los
Laplacianos normalizados L⁺_sym = I − D⁺^{-1/2} A⁺ D⁺^{-1/2} (idem L⁻_sym) y
resuelve

    (L⁺_sym + τ⁻ I) v = λ (L⁻_sym + τ⁺ I) v .

La variante no normalizada (variant="sponge") usa (L⁺ + τ⁻D⁻) v = λ(L⁻ + τ⁺D⁺) v.

Asignación para k = 2: signo del eigenvector de menor eigenvalor. El paper
agrupa con k-means los k eigenvectores inferiores; en estas redes semestrales
(dispersas, con muchos nodos de grado bajo) ese k-means colapsa en un bloque
gigante con 2–5 nodos y satisface MENOS aristas que una partición al azar,
mientras que el signo del primer eigenvector da bloques balanceados que
satisfacen ~80 % de las aristas (diagnóstico en el docstring de
scripts/analysis_core_detector_overlap.py). Se deja `assign="kmeans"`
disponible para reproducir ese diagnóstico.

Implementación densa (<= ~520 nodos por snapshot). Se suma ε·I al lado
derecho para garantizar que sea definido positivo.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh


@dataclass
class SPONGEResult:
    x: np.ndarray          # asignación {-1, +1} por nodo
    nodes: list
    eigenvalues: np.ndarray


def _kmeans_2(Y: np.ndarray, seed: int, n_init: int = 20, max_iter: int = 100):
    rng = np.random.default_rng(seed)
    best_lab, best_inertia = None, np.inf
    for _ in range(n_init):
        C = Y[rng.choice(len(Y), size=2, replace=False)].copy()
        for _ in range(max_iter):
            dist = ((Y[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
            lab = dist.argmin(axis=1)
            newC = np.array([Y[lab == c].mean(axis=0) if (lab == c).any() else C[c]
                             for c in range(2)])
            if np.allclose(newC, C):
                break
            C = newC
        inertia = ((Y - C[lab]) ** 2).sum()
        if inertia < best_inertia:
            best_lab, best_inertia = lab, inertia
    return best_lab


def _inv_sqrt(d: np.ndarray) -> np.ndarray:
    out = np.zeros_like(d)
    out[d > 0] = 1.0 / np.sqrt(d[d > 0])
    return out


def run_sponge(A, nodes: list, k: int = 2, variant: str = "sym",
               tau_pos: float = 1.0, tau_neg: float = 1.0,
               assign: str = "sign", eps: float = 1e-6,
               seed: int = 42) -> SPONGEResult:
    if k != 2:
        raise NotImplementedError("Solo k=2 (bipartición) en esta tesis.")
    A = A.toarray() if hasattr(A, "toarray") else np.asarray(A, dtype=float)
    A = A.astype(float)
    n = len(A)
    Ap, An = np.clip(A, 0, None), np.clip(-A, 0, None)
    dp, dn = Ap.sum(axis=1), An.sum(axis=1)
    if variant == "sym":
        ip, inn = _inv_sqrt(dp), _inv_sqrt(dn)
        Lp = np.eye(n) - ip[:, None] * Ap * ip[None, :]
        Ln = np.eye(n) - inn[:, None] * An * inn[None, :]
        left = Lp + tau_neg * np.eye(n)
        right = Ln + tau_pos * np.eye(n) + eps * np.eye(n)
    elif variant == "sponge":
        Lp, Ln = np.diag(dp) - Ap, np.diag(dn) - An
        left = Lp + tau_neg * np.diag(dn)
        right = Ln + tau_pos * np.diag(dp) + eps * np.eye(n)
    else:
        raise ValueError(variant)
    vals, vecs = eigh(left, right, subset_by_index=[0, k - 1])
    if assign == "sign":
        x = np.sign(vecs[:, 0]).astype(int)
        x[x == 0] = 1
    elif assign == "kmeans":
        Y = vecs / (np.linalg.norm(vecs, axis=0, keepdims=True) + 1e-12)
        x = np.where(_kmeans_2(Y, seed) == 0, 1, -1)
    else:
        raise ValueError(assign)
    return SPONGEResult(x=x, nodes=list(nodes), eigenvalues=vals)
