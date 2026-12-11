"""
metrics/alignment_lto.py
========================
Align_T con partición leave-topic-out (LTO), parametrizado para análisis de
sensibilidad (k_min por (tema, par), beta de PCD).

Reproduce el protocolo de scripts/analysis_align_t_controls.py:
  * partición x = PCD sobre la red AGREGADA 2014–2026 (no por semestre),
    regla de signo "sum" y k_min_global = 3 por par;
  * pares por (tema, par) con k_min_topic interacciones (2 en la tesis);
  * x_{-T} = PCD sobre la red agregada sin las interacciones del tema T;
  * null = permutación de signos dentro de T (n_perm), seed = seed + j.

Usado por scripts/analysis_align_t_kmin3.py y scripts/analysis_beta_align_lto.py.
"""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pandas as pd

from signed_cleavage.detectors.pcd import run_pcd
from signed_cleavage.graph.builder import adjacency_matrix, build_signed_graph
from signed_cleavage.metrics.alignment import (align_T_from_pairs, align_T_sign_null,
                                     topic_pair_table)
from signed_cleavage.paths import RESULTS_DIR

K_MIN_GLOBAL, MIN_EDGES_TOPIC = 3, 50
PCD_DEFAULTS = dict(alpha=1.0, beta=0.01, n_restarts=10, max_iter=50, seed=42)


def load_macro(results_dir=RESULTS_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Corpus con columna `macro` y su subconjunto temático (sin politica/otro)."""
    df = pd.read_parquet(results_dir / "stage0_clean.parquet")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).reset_index(drop=True)
    m = pd.read_csv(results_dir / "topic_macro_mapping.csv")
    df["macro"] = df["topic"].map(dict(zip(m["topic"], m["macro_topic"]))).fillna("otro")
    df_macro = df[~df["macro"].isin(["politica", "otro"])].copy()
    df_macro["topic"] = df_macro["macro"]
    return df, df_macro


def valid_topics(df_macro: pd.DataFrame, k_min_topic: int = 2,
                 min_edges: int = MIN_EDGES_TOPIC) -> list[str]:
    sizes = topic_pair_table(df_macro, k_min=k_min_topic).groupby("topic").size()
    return sorted(sizes[sizes >= min_edges].index)


def global_partition(df: pd.DataFrame, k_min_global: int = K_MIN_GLOBAL, **pcd_kw) -> dict:
    kw = {**PCD_DEFAULTS, **pcd_kw}
    with contextlib.redirect_stdout(io.StringIO()):
        G = build_signed_graph(df, sign_rule="sum", k_min=k_min_global)
        A, nodes = adjacency_matrix(G)
        res = run_pcd(A, nodes, **kw)
    return {res.nodes[i]: int(res.x[i]) for i in range(len(res.nodes))}


def lto_partitions(df: pd.DataFrame, topics: list[str], **pcd_kw) -> dict:
    """x_{-T} para cada tema T (PCD sin las interacciones de T)."""
    return {t: global_partition(df[df["macro"] != t], **pcd_kw) for t in topics}


def lto_align(pairs: pd.DataFrame, x_lto: dict, topics: list[str],
              n_perm: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Align_T(T) respecto de x_{-T}, con null de permutación de signos."""
    rows = []
    for j, t in enumerate(topics):
        pt = pairs[pairs["topic"] == t]
        a, n = align_T_from_pairs(pt, x_lto[t]).get(t, (np.nan, 0))
        null = align_T_sign_null(pt, x_lto[t], n_perm=n_perm, seed=seed + j)
        null = null[~np.isnan(null)]
        p = (np.sum(null >= a) + 1) / (len(null) + 1) if len(null) else np.nan
        rows.append({"macro_topic": t, "n_pairs_topic": len(pt), "n_pairs_lto": n,
                     "align_T_lto": a, "sign_null_mean_lto": null.mean() if len(null) else np.nan,
                     "sign_null_std_lto": null.std() if len(null) else np.nan,
                     "p_lto_one_sided": p})
    return pd.DataFrame(rows)
