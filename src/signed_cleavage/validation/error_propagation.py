"""
validation/error_propagation.py
===============================
Propagación del error de extracción (Capa 1) a las cláusulas del clivaje
(revisión 2026-12-10, PR-07-propagacion-error).

La validación del Apéndice C mide el error por relación y artículo; aquí se
pregunta cuánto cambiarían las medidas agregadas por semestre si ese error
estuviera en el corpus. Se perturba la tabla de interacciones
(``stage0_clean.parquet``) ANTES de agregar a pares, y se recalcula todo con
las mismas funciones del paquete que usan los scripts originales:

  inversión de signo  exactamente round(ε·N) interacciones cambian de signo,
                      (a) uniforme sobre todas, o (b) concentradas en las que
                      tienen algún actor fuera del roster (mismo número total).
  pérdida de aristas  cada interacción se conserva con probabilidad igual al
                      recall observado según cuántos de sus actores están en
                      el roster (2 -> 0,52; 1 -> 0,33; 0 -> 0,33, porque el
                      0/6 del gold es demasiado chico para usarlo).

Medidas (las de los scripts originales):
  POL_e y su null     signed_cleavage.metrics.structural.polarization_per_edge sobre la
                      x de run_pcd; null = el mismo procedimiento con signos
                      permutados (signed_cleavage.metrics.temporal.permute_signs), como
                      scripts/analysis_cl1_bipartition_null.py.
  Cl3                 acuerdo de bloque entre semestres consecutivos
                      (signed_cleavage.metrics.temporal.side_agreement sobre
                      _principal_eigvec), null de signos permutados, como
                      scripts/analysis_stability_null.py.
  Cl4                 concordancia bloque PCD <-> bloque político sobre los
                      actores del plano (signed_cleavage.core.plane.plane_roles, grado
                      >= 5) con etiqueta izq/der, mejor de las dos asignaciones,
                      null de 1000 permutaciones de etiquetas, como
                      scripts/analysis_cl4_anchoring.py.
  Align_T LTO         signed_cleavage.metrics.alignment.align_T_from_pairs contra la
                      partición global sin el tema, null de signos dentro del
                      tema, como scripts/analysis_align_t_controls.py.
"""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pandas as pd

from signed_cleavage.core.plane import plane_roles
from signed_cleavage.detectors.pcd import run_pcd
from signed_cleavage.graph.builder import (adjacency_matrix, build_signed_graph,
                                 sparse_adjacency_matrix)
from signed_cleavage.metrics.alignment import (align_T_from_pairs, align_T_sign_null,
                                     topic_pair_table)
from signed_cleavage.metrics.structural import polarization_per_edge
from signed_cleavage.metrics.temporal import _principal_eigvec, permute_signs, side_agreement

# Parámetros preregistrados (README.md)
SEED = 42
PCD_KW = dict(alpha=1.0, beta=0.01, n_restarts=10, max_iter=50, seed=SEED)
K_MIN, K_MIN_TOPIC = 3, 2
PLANE_MIN_DEG, CL4_MIN_N, CL4_N_PERM = 5, 8, 1000
JUNK = {"0", "nan", ""}
# Recall observado de la extracción heredada por tipo de par (Ap. C)
RECALL_BY_ROSTER = {2: 0.52, 1: 0.33, 0: 0.33}


def semester(dates: pd.Series) -> pd.Series:
    """Etiqueta de semestre como en signed_cleavage.graph.builder.build_snapshots."""
    d = pd.to_datetime(dates)
    return d.dt.year.astype(str) + "-H" + np.where(d.dt.month <= 6, "1", "2")


def roster_count(df: pd.DataFrame, roster: set) -> np.ndarray:
    """Número de actores del roster (0, 1 o 2) en cada interacción."""
    return (df["actor_1"].isin(roster).to_numpy().astype(int)
            + df["actor_2"].isin(roster).to_numpy().astype(int))


def flip_signs(sign: np.ndarray, n_roster: np.ndarray, eps: float, mode: str,
               rng: np.random.Generator) -> np.ndarray:
    """Invierte exactamente round(eps·N) signos.

    mode='uniform': elegidos al azar entre todas las interacciones.
    mode='off_roster': elegidos entre las que tienen algún actor fuera del
    roster (n_roster < 2); si no alcanzan, se invierten todas ellas.
    """
    out = np.asarray(sign).copy()
    n_flip = int(round(eps * len(out)))
    if n_flip == 0:
        return out
    if mode == "uniform":
        pool = np.arange(len(out))
    elif mode == "off_roster":
        pool = np.flatnonzero(np.asarray(n_roster) < 2)
    else:
        raise ValueError(mode)
    idx = rng.choice(pool, size=min(n_flip, len(pool)), replace=False)
    out[idx] = -out[idx]
    return out


def thin_mask(n_roster: np.ndarray, rng: np.random.Generator,
              recall: dict = RECALL_BY_ROSTER) -> np.ndarray:
    """Máscara de interacciones conservadas con probabilidad recall[n_roster]."""
    p = np.vectorize(recall.get)(np.asarray(n_roster)).astype(float)
    return rng.random(len(p)) < p


def perturb(df: pd.DataFrame, n_roster: np.ndarray, eps: float, mode: str,
            thin: bool, rng: np.random.Generator) -> pd.DataFrame:
    """Aplica primero la pérdida de aristas (si thin) y luego la inversión."""
    keep = thin_mask(n_roster, rng) if thin else np.ones(len(df), dtype=bool)
    out = df.loc[keep].copy()
    if eps > 0:
        out["sign"] = flip_signs(out["sign"].to_numpy(), n_roster[keep], eps, mode, rng)
    return out


def _quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def snapshot_matrix(df_period: pd.DataFrame):
    """(A csr, nodes) del snapshot de un semestre: regla 'sum', k_min=3."""
    G = _quiet(build_signed_graph, df_period, sign_rule="sum", k_min=K_MIN)
    if G.number_of_nodes() < 5:
        return None, []
    A, nodes = sparse_adjacency_matrix(G)
    return A.tocsr(), nodes


def pcd_x(A, nodes) -> np.ndarray:
    return np.asarray(_quiet(run_pcd, A, nodes, **PCD_KW).x, dtype=float)


def pole_with_null(A, nodes, n_null: int, rng: np.random.Generator) -> tuple:
    """POL_e observado, media del null de procedimiento, p unilateral y x."""
    x = pcd_x(A, nodes)
    obs = polarization_per_edge(A, x)
    null = np.array([polarization_per_edge(B, pcd_x(B, nodes))
                     for B in (permute_signs(A, rng) for _ in range(n_null))])
    null = null[~np.isnan(null)]
    p = ((np.sum(null >= obs) + 1) / (len(null) + 1)
         if len(null) and not np.isnan(obs) else np.nan)
    return obs, float(null.mean()) if len(null) else np.nan, p, x


def _best_acc(x: np.ndarray, y: np.ndarray) -> float:
    a = float(np.mean(x == y))
    return max(a, 1.0 - a)


def cl4_concordance(A, nodes, x, labels: pd.DataFrame,
                    rng: np.random.Generator) -> tuple:
    """(acc, acc_null, p, n) de Cl4 en un semestre; NaN si n < 8 o un solo bloque.

    labels: DataFrame con columnas actor, bloque (izq/der/ctr)."""
    plane = plane_roles(A, nodes, x, PLANE_MIN_DEG, exclude=JUNK)
    d = plane.merge(labels[["actor", "bloque"]], on="actor", how="inner")
    d = d[d["bloque"].isin(["izq", "der"])]
    if len(d) < CL4_MIN_N or d["bloque"].nunique() < 2:
        return np.nan, np.nan, np.nan, len(d)
    xb = (d["block"].to_numpy() > 0).astype(int)
    y = (d["bloque"].to_numpy() == "izq").astype(int)
    acc = _best_acc(xb, y)
    null = np.array([_best_acc(xb, rng.permutation(y)) for _ in range(CL4_N_PERM)])
    return acc, float(null.mean()), (np.sum(null >= acc) + 1) / (CL4_N_PERM + 1), len(d)


def side_agreement_series(mats: dict, n_null: int, rng: np.random.Generator) -> pd.DataFrame:
    """Acuerdo de bloque t -> t+1 con su null de signos permutados.

    mats: {periodo: (A, nodes)} ordenable; periodos sin red (None) se saltan
    en la transición que los involucra."""
    P = sorted(mats)
    U = {p: _principal_eigvec(mats[p][0]) for p in P if mats[p][0] is not None}
    rows = []
    for a, b in zip(P[:-1], P[1:]):
        if a not in U or b not in U:
            rows.append({"period": a, "side": np.nan, "side_null": np.nan, "p_side": np.nan})
            continue
        (Aa, na), (Ab, nb) = mats[a], mats[b]
        s = side_agreement(U[a], na, U[b], nb)
        sn = np.array([side_agreement(_principal_eigvec(permute_signs(Aa, rng)), na,
                                      _principal_eigvec(permute_signs(Ab, rng)), nb)
                       for _ in range(n_null)])
        sn = sn[~np.isnan(sn)]
        rows.append({"period": a, "side": s,
                     "side_null": float(sn.mean()) if len(sn) else np.nan,
                     "p_side": ((np.sum(sn >= s) + 1) / (len(sn) + 1)
                                if len(sn) and not np.isnan(s) else np.nan)})
    return pd.DataFrame(rows)


def global_partition(df: pd.DataFrame) -> dict:
    """Partición PCD de la red agregada (k_min=3), como analysis_align_t_controls."""
    G = _quiet(build_signed_graph, df, sign_rule="sum", k_min=K_MIN)
    A, nodes = adjacency_matrix(G)
    res = _quiet(run_pcd, A, nodes, **PCD_KW)
    return {res.nodes[i]: int(res.x[i]) for i in range(len(res.nodes))}


def align_t_lto(df: pd.DataFrame, topics: list, n_perm: int = 1000,
                seed: int = SEED) -> pd.DataFrame:
    """Align_T leave-topic-out por macro-tema (df con columna 'macro').

    Devuelve topic, n_pairs, align_T_lto, null_mean, p (unilateral)."""
    dm = df[df["macro"].isin(topics)].copy()
    dm["topic"] = dm["macro"]
    pairs = topic_pair_table(dm, k_min=K_MIN_TOPIC)
    rows = []
    for j, t in enumerate(topics):
        x_lto = global_partition(df[df["macro"] != t])
        pt = pairs[pairs["topic"] == t]
        a, n = align_T_from_pairs(pt, x_lto).get(t, (np.nan, 0))
        nl = align_T_sign_null(pt, x_lto, n_perm=n_perm, seed=seed + j) if n else np.array([])
        nl = nl[~np.isnan(nl)]
        rows.append({"topic": t, "n_pairs": n, "align_T_lto": a,
                     "null_mean": float(nl.mean()) if len(nl) else np.nan,
                     "p": ((np.sum(nl >= a) + 1) / (len(nl) + 1)
                           if len(nl) and not np.isnan(a) else np.nan)})
    return pd.DataFrame(rows)
