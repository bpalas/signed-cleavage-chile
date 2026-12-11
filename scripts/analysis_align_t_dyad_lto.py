"""
scripts/analysis_align_t_dyad_lto.py
====================================
Leave-topic-out a nivel de PAR para Align_T (re-review 2026-11-29, N2).

El LTO de analysis_align_t_controls.py quita las interacciones del tema τ,
pero los mismos pares de actores siguen informando el eje global desde otros
temas. Aquí se estima la partición x_{-τ} sin NINGUNA interacción de los pares
que aparecen en el subgrafo de τ, y se mide Align_T(τ) contra x_{-τ}, frente al
null de permutación de signos dentro de τ (1000 perm, BH).

Es el control más estricto: el eje no puede "ver" ninguna relación entre los
actores cuyo conflicto temático se evalúa.

Mismo mapping canónico y parámetros preregistrados que
analysis_align_t_controls.py.

Salida: results/analysis_align_t_dyad_lto.csv
Uso:    set PYTHONIOENCODING=utf-8 && python scripts/analysis_align_t_dyad_lto.py
"""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

from signed_cleavage.detectors.pcd import run_pcd
from signed_cleavage.graph.builder import adjacency_matrix, build_signed_graph
from signed_cleavage.metrics.alignment import align_T_from_pairs, align_T_sign_null, topic_pair_table
from signed_cleavage.paths import RESULTS_DIR as RESULTS

N_PERM, SEED = 1000, 42
K_MIN_GLOBAL, K_MIN_TOPIC, MIN_EDGES_TOPIC = 3, 2, 50


def partition(df: pd.DataFrame) -> dict:
    with contextlib.redirect_stdout(io.StringIO()):
        G = build_signed_graph(df, sign_rule="sum", k_min=K_MIN_GLOBAL)
        A, nodes = adjacency_matrix(G)
        r = run_pcd(A, nodes, alpha=1.0, beta=0.01, n_restarts=10, max_iter=50, seed=SEED)
    return {r.nodes[i]: int(r.x[i]) for i in range(len(r.nodes))}


def main() -> None:
    df = pd.read_parquet(RESULTS / "stage0_clean.parquet")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).reset_index(drop=True)
    m = pd.read_csv(RESULTS / "topic_macro_mapping.csv")
    df["macro"] = df["topic"].map(dict(zip(m["topic"], m["macro_topic"]))).fillna("otro")
    lo = np.where(df["actor_1"] < df["actor_2"], df["actor_1"], df["actor_2"])
    hi = np.where(df["actor_1"] < df["actor_2"], df["actor_2"], df["actor_1"])
    df["pair"] = list(zip(lo, hi))

    dm = df[~df["macro"].isin(["politica", "otro"])].copy()
    dm["topic"] = dm["macro"]
    pairs = topic_pair_table(dm, k_min=K_MIN_TOPIC)
    sz = pairs.groupby("topic").size()
    topics = sorted(sz[sz >= MIN_EDGES_TOPIC].index)

    rows = []
    for j, t in enumerate(topics):
        pt = pairs[pairs["topic"] == t]
        tp = set(zip(pt["a"], pt["b"]))
        x = partition(df[~df["pair"].isin(tp)])
        a, n = align_T_from_pairs(pt, x).get(t, (np.nan, 0))
        null = align_T_sign_null(pt, x, n_perm=N_PERM, seed=SEED + j)
        null = null[~np.isnan(null)]
        rows.append({"macro_topic": t, "n_pairs": n, "align_T_dyad_lto": round(a, 4),
                     "sign_null_mean": round(float(null.mean()), 4),
                     "p_one_sided": (np.sum(null >= a) + 1) / (len(null) + 1)})
        print(f"{t:26s} align={a:.3f} (n={n}) null={null.mean():.3f}")
    d = pd.DataFrame(rows)
    d["q_BH"] = false_discovery_control(d["p_one_sided"], method="bh")
    d.to_csv(RESULTS / "analysis_align_t_dyad_lto.csv", index=False)
    print(f"\nmedia {d.align_T_dyad_lto.mean():.3f} vs null {d.sign_null_mean.mean():.3f}; "
          f"q<0,05 en {(d.q_BH < 0.05).sum()}/{len(d)}")


if __name__ == "__main__":
    main()
