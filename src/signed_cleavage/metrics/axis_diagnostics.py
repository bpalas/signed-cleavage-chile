"""
metrics/axis_diagnostics.py
===========================
Diagnósticos del eje de clivaje (revisión nocturna 2026-12-10: PR-04, PR-05, PR-06).

Complementa a ``metrics/temporal.py`` (que define r_t y el acuerdo de bloque):

  - Potencia de la serie de estabilidad (PR-06): dónde cae una transición
    dentro de la distribución de las demás (rango, percentil, z), intervalo de
    predicción leave-one-out y la caída mínima detectable (MDE).
  - Localización del eje (PR-04): IPR de v_1, nodos efectivos, cuántos
    actores concentran la mitad de ||v_1||^2, y el eigenvector de la adyacencia
    normalizada D^{-1/2} A D^{-1/2} (D con |A|) como control.
  - Nulls con desfase (PR-05): permutación de etiquetas de actor dentro de
    deciles de grado, que conserva la bipartición y la centralidad de ambos
    periodos y solo destruye la identidad de quién está en cada lado.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.sparse import csr_matrix, diags, issparse

from signed_cleavage.metrics.temporal import _principal_eigvec


# ---- Potencia de la serie de transiciones (PR-06) -------------------------- #

def transition_position(values, idx: int, alpha: float = 0.05,
                        power: float = 0.80) -> dict:
    """
    Posición de ``values[idx]`` dentro de la serie ``values`` (sin NaN).

    Devuelve
      rank_low      rango desde abajo (1 = el valor más bajo; empates: mínimo)
      percentile    100 * (rank_low - 1) / (n - 1)  (0 = mínimo, 100 = máximo)
      z             (x - media) / DE de la serie completa (ddof=1)
      z_loo         (x - media_otros) / DE_otros
      pi_lo, pi_hi  intervalo de predicción leave-one-out al 1 - alpha
                    (bilateral): media_otros ± t_{1-alpha/2, m-1} DE_otros sqrt(1 + 1/m)
      thr_5         umbral unilateral: un valor por debajo de
                    media_otros - t_{1-alpha, m-1} DE_otros sqrt(1 + 1/m)
                    se declararía una caída (alpha unilateral)
      mde_50        caída mínima detectable con potencia 0,5 (= media_otros - thr_5)
      mde_80        caída mínima detectable con potencia ``power``:
                    (t_{1-alpha} + z_power) DE_otros sqrt(1 + 1/m)
      drop          media_otros - x (positivo = caída)
      p_one_sided   P(T_{m-1} <= (x - media_otros) / (DE_otros sqrt(1+1/m)))
    con m = n - 1 el número de transiciones restantes.
    """
    v = np.asarray(values, dtype=float)
    x = v[idx]
    if np.isnan(x):
        raise ValueError("values[idx] es NaN")
    allv = v[~np.isnan(v)]
    others = np.delete(v, idx)
    others = others[~np.isnan(others)]
    n, m = len(allv), len(others)
    if m < 3:
        raise ValueError("se necesitan al menos 3 transiciones de referencia")
    mu, sd = others.mean(), others.std(ddof=1)
    se_pred = sd * np.sqrt(1.0 + 1.0 / m)
    t2 = stats.t.ppf(1 - alpha / 2, m - 1)
    t1 = stats.t.ppf(1 - alpha, m - 1)
    rank_low = int(np.sum(allv < x)) + 1
    return {
        "n": n,
        "value": float(x),
        "rank_low": rank_low,
        "percentile": 100.0 * (rank_low - 1) / (n - 1),
        "z": float((x - allv.mean()) / allv.std(ddof=1)),
        "mean_others": float(mu),
        "sd_others": float(sd),
        "z_loo": float((x - mu) / sd),
        "pi_lo": float(mu - t2 * se_pred),
        "pi_hi": float(mu + t2 * se_pred),
        "thr_5": float(mu - t1 * se_pred),
        "mde_50": float(t1 * se_pred),
        "mde_80": float((t1 + stats.norm.ppf(power)) * se_pred),
        "drop": float(mu - x),
        "p_one_sided": float(stats.t.cdf((x - mu) / se_pred, m - 1)),
    }


def new_actor_fraction(u_t, nodes_t, u_t1, nodes_t1,
                       implicated_only: bool = False) -> float:
    """
    Fracción de los actores de los bloques en t+1 que no estaban en t.

    Los bloques son los dos lados de sgn(u_{t+1}) (todo nodo con u != 0).
    Con ``implicated_only`` se restringe a la mitad más implicada de t+1
    (|u_{t+1}| >= mediana), análoga a la del acuerdo de bloque.
    """
    del u_t  # solo importa la presencia en t
    present = set(nodes_t)
    u1 = np.abs(np.asarray(u_t1, dtype=float))
    keep = u1 > 0
    if implicated_only:
        keep &= u1 >= np.median(u1)
    sel = [n for n, k in zip(nodes_t1, keep) if k]
    if not sel:
        return float("nan")
    return float(np.mean([n not in present for n in sel]))


# ---- Localización del eje (PR-04) ------------------------------------------ #

def ipr(v) -> float:
    """Razón de participación inversa sum v_i^4 / (sum v_i^2)^2; 1/IPR = nodos efectivos."""
    v = np.asarray(v, dtype=float)
    s2 = float(np.sum(v ** 2))
    if s2 <= 0:
        return float("nan")
    return float(np.sum(v ** 4) / s2 ** 2)


def n_for_mass(v, frac: float = 0.5) -> int:
    """Mínimo número de nodos cuya suma de v_i^2 supera ``frac`` de ||v||^2."""
    w = np.sort(np.asarray(v, dtype=float) ** 2)[::-1]
    tot = w.sum()
    if tot <= 0:
        return 0
    return int(np.searchsorted(np.cumsum(w) / tot, frac, side="right") + 1)


def abs_pearson(a, b) -> float:
    """|Pearson| entre dos vectores alineados (NaN si alguno es constante)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(abs(np.corrcoef(a, b)[0, 1]))


def normalized_adjacency(A) -> csr_matrix:
    """D^{-1/2} A D^{-1/2}, con D_ii = sum_j |A_ij| (nodos aislados: fila nula)."""
    A_s = (A if issparse(A) else csr_matrix(A)).tocsr().astype(float)
    d = np.asarray(abs(A_s).sum(axis=1)).ravel()
    inv = np.zeros_like(d)
    inv[d > 0] = 1.0 / np.sqrt(d[d > 0])
    Dm = diags(inv)
    return (Dm @ A_s @ Dm).tocsr()


def largest_component(A) -> np.ndarray:
    """Máscara booleana de la mayor componente conexa de |A|."""
    from scipy.sparse.csgraph import connected_components

    A_s = (A if issparse(A) else csr_matrix(A)).tocsr()
    _, lab = connected_components(abs(A_s), directed=False)
    return lab == np.argmax(np.bincount(lab))


def normalized_axis(A, lcc_only: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """
    Eigenvector del mayor eigenvalor algebraico de D^{-1/2} A D^{-1/2} (|A| en D).

    Con ``lcc_only`` (por defecto) se calcula sobre la mayor componente conexa:
    toda componente balanceada (en particular cualquier árbol o díada aislada)
    tiene eigenvalor exactamente 1 en el operador normalizado, que es la cota
    superior, así que sin esa restricción el eigenvector se localiza en una
    componente pequeña y no describe el eje. Se usa descomposición densa
    (eigenvalores agrupados cerca de 1). Devuelve (vector sobre los nodos de
    la máscara, máscara).
    """
    A_s = (A if issparse(A) else csr_matrix(A)).tocsr().astype(float)
    mask = largest_component(A_s) if lcc_only else np.ones(A_s.shape[0], bool)
    N = normalized_adjacency(A_s[mask][:, mask]).toarray()
    _, vecs = np.linalg.eigh(N)
    v = vecs[:, -1]
    return v / np.linalg.norm(v), mask


# ---- Null de identidad para los desfases (PR-05) --------------------------- #

def degree_stratified_relabel(u, A, rng: np.random.Generator,
                              n_bins: int = 10) -> np.ndarray:
    """
    Permuta las entradas de ``u`` entre nodos del mismo decil de grado de A.

    Aplicado al eje de t+k conserva intacta su bipartición (mismas entradas,
    misma nitidez, misma relación grado-lado) y la centralidad aproximada de
    cada posición; solo destruye la identidad del actor que ocupa cada lado.
    Los estratos son cuantiles del grado ponderado sum_j |A_ij| con los empates
    siempre en el mismo estrato (a diferencia de ``nulls.degree_deciles``, que
    rompe empates por orden de nodo y podría alinear estratos con el orden de
    aparición); con muchos empates hay menos de ``n_bins`` estratos.
    """
    u = np.asarray(u, dtype=float)
    deg = (np.asarray(abs(A).sum(axis=1)).ravel() if issparse(A)
           else np.abs(np.asarray(A)).sum(axis=1))
    if np.ptp(deg) == 0:
        strata = np.zeros(len(u), dtype=int)
    else:
        strata = pd.qcut(deg, min(n_bins, len(u)), labels=False,
                         duplicates="drop")
    out = u.copy()
    for s in np.unique(strata):
        ix = np.flatnonzero(strata == s)
        out[ix] = u[rng.permutation(ix)]
    return out


# ---- Carga común ------------------------------------------------------------ #

def semester_matrices(df: pd.DataFrame) -> tuple[list[str], dict]:
    """
    Snapshots semestrales con la configuración de la tesis (sign_rule='sum',
    k_min=3), como en scripts/analysis_stability_null.py.

    Devuelve (periodos ordenados, {periodo: (A_csr, nodos)}).
    """
    import contextlib
    import io

    from signed_cleavage.graph.builder import build_snapshots, sparse_adjacency_matrix

    with contextlib.redirect_stdout(io.StringIO()):
        snaps = build_snapshots(df, window="semester", sign_rule="sum", k_min=3)
    P = sorted(snaps)
    return P, {p: sparse_adjacency_matrix(snaps[p]) for p in P}


def side_shuffle(u, rng: np.random.Generator) -> np.ndarray:
    """
    Conserva |u_i| de cada actor y permuta los lados sgn(u) entre actores.

    Null de "magnitud persistente, lado aleatorio": mantiene exactamente la
    centralidad en el eje de cada actor y el tamaño de los bloques; solo
    destruye qué lado ocupa cada uno. Es el null más exigente para r, cuya
    parte atribuible a la persistencia de la magnitud queda en el null.
    """
    u = np.asarray(u, dtype=float)
    return np.abs(u) * rng.permutation(np.sign(u))
