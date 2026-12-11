"""
scripts/analysis_align_t_controls.py
====================================
Controles de circularidad para Align_T (peer review 2026-11-22, crítico C2).

Problema: la bipartición global x se estima con PCD sobre TODAS las
interacciones, incluidas las del tema τ, así que cualquier subconjunto de
aristas concuerda con x por encima de 0,5. El null de permutación de signos
(media ~0,5) no es el contrafactual relevante.

Dos controles, sobre el mapping CANÓNICO de macro-temas (topic_macro_mapping.csv,
el que usa run.py; 15 temas con >= 50 aristas):

  (A) leave-topic-out (LTO): x_{-τ} = PCD sobre la red global SIN las
      interacciones de τ. Se mide Align_T(τ) contra x_{-τ} y se contrasta con
      el null de permutación de signos dentro de τ (1000 perm). Test
      unilateral (H02: Align_T > azar), corrección BH.
  (B) null de etiquetas: se barajan las etiquetas de tema entre interacciones
      (1000 perm; preserva tamaños de tema y la x global). Da el Align_T
      esperado de un "tema" arbitrario del mismo tamaño. Test bilateral:
      ¿el tema está MÁS o MENOS alineado que el promedio? Corrección BH.

Parámetros preregistrados: alpha=1, beta=0.01, n_restarts=10, max_iter=50,
seed=42, k_min global=3, k_min tema=2, min_edges_topic=50, n_perm=1000.

Salida: results/analysis_align_t_controls.csv
Uso:    set PYTHONIOENCODING=utf-8 && python scripts/analysis_align_t_controls.py
"""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

from signed_cleavage.detectors.pcd import run_pcd
from signed_cleavage.graph.builder import adjacency_matrix, build_signed_graph
from signed_cleavage.metrics.alignment import (align_T_from_pairs, align_T_label_shuffle_null,
                                     align_T_sign_null, topic_pair_table)
from signed_cleavage.paths import RESULTS_DIR as RESULTS

N_PERM = 1000
SEED = 42
K_MIN_GLOBAL, K_MIN_TOPIC, MIN_EDGES_TOPIC = 3, 2, 50
ALPHA, BETA, N_RESTARTS, MAX_ITER = 1.0, 0.01, 10, 50


def global_partition(df: pd.DataFrame) -> dict:
    with contextlib.redirect_stdout(io.StringIO()):
        G = build_signed_graph(df, sign_rule="sum", k_min=K_MIN_GLOBAL)
        A, nodes = adjacency_matrix(G)
        res = run_pcd(A, nodes, alpha=ALPHA, beta=BETA,
                      n_restarts=N_RESTARTS, max_iter=MAX_ITER, seed=SEED)
    return {res.nodes[i]: int(res.x[i]) for i in range(len(res.nodes))}


def main() -> None:
    df = pd.read_parquet(RESULTS / "stage0_clean.parquet")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).reset_index(drop=True)

    m = pd.read_csv(RESULTS / "topic_macro_mapping.csv")
    df["macro"] = df["topic"].map(dict(zip(m["topic"], m["macro_topic"]))).fillna("otro")
    df_macro = df[~df["macro"].isin(["politica", "otro"])].copy()
    df_macro["topic"] = df_macro["macro"]

    pairs = topic_pair_table(df_macro, k_min=K_MIN_TOPIC)
    sizes = pairs.groupby("topic").size()
    topics = sorted(sizes[sizes >= MIN_EDGES_TOPIC].index)
    pairs = pairs[pairs["topic"].isin(topics)]
    print(f"Macro-temas válidos: {len(topics)} -> {topics}")

    # --- Partición global (con todas las interacciones) -------------------- #
    x_full = global_partition(df)
    obs = align_T_from_pairs(pairs, x_full)

    # Chequeo de equivalencia con el cálculo previo (networkx)
    prev = RESULTS / "analysis_align_t_fdr.csv"
    if prev.exists():
        p = pd.read_csv(prev).set_index("macro_topic")["align_T"]
        diff = max(abs(round(obs[t][0], 4) - p[t]) for t in topics if t in p.index)
        print(f"Máx. diferencia vs analysis_align_t_fdr.csv: {diff:.4f}")

    # --- (B) null de etiquetas -------------------------------------------- #
    print(f"Null de etiquetas ({N_PERM} perm)...")
    null_lab = align_T_label_shuffle_null(df_macro[df_macro["topic"].isin(topics)],
                                          x_full, topics, k_min=K_MIN_TOPIC,
                                          n_perm=N_PERM, seed=SEED)

    rows = []
    for j, t in enumerate(topics):
        nl = null_lab[:, j][~np.isnan(null_lab[:, j])]
        a, n = obs[t]
        hi = (np.sum(nl >= a) + 1) / (len(nl) + 1)
        lo = (np.sum(nl <= a) + 1) / (len(nl) + 1)
        rows.append({"macro_topic": t, "n_pairs": n, "align_T": round(a, 4),
                     "label_null_mean": round(nl.mean(), 4),
                     "label_null_std": round(nl.std(), 4),
                     "delta_vs_label_null": round(a - nl.mean(), 4),
                     "p_label_two_sided": min(1.0, 2 * min(hi, lo))})

    # --- (A) leave-topic-out ---------------------------------------------- #
    print("Leave-topic-out (PCD sin cada tema)...")
    for j, t in enumerate(topics):
        x_lto = global_partition(df[df["macro"] != t])
        pt = pairs[pairs["topic"] == t]
        a_lto, n_lto = align_T_from_pairs(pt, x_lto).get(t, (np.nan, 0))
        null_s = align_T_sign_null(pt, x_lto, n_perm=N_PERM, seed=SEED + j)
        null_s = null_s[~np.isnan(null_s)]
        p_s = (np.sum(null_s >= a_lto) + 1) / (len(null_s) + 1)
        rows[j].update({"align_T_lto": round(a_lto, 4), "n_pairs_lto": n_lto,
                        "sign_null_mean_lto": round(null_s.mean(), 4),
                        "sign_null_std_lto": round(null_s.std(), 4),
                        "p_lto_one_sided": p_s})
        print(f"  {t:26s} full={obs[t][0]:.3f}  lto={a_lto:.3f}  "
              f"null={null_s.mean():.3f}±{null_s.std():.3f}")

    out = pd.DataFrame(rows)
    out["q_label_BH"] = false_discovery_control(out["p_label_two_sided"], method="bh")
    out["q_lto_BH"] = false_discovery_control(out["p_lto_one_sided"], method="bh")
    out["gradacion"] = np.where(out["q_label_BH"] >= 0.05, "promedio",
                                np.where(out["delta_vs_label_null"] > 0,
                                         "sobre_promedio", "bajo_promedio"))
    out = out.sort_values("align_T", ascending=False).reset_index(drop=True)
    path = RESULTS / "analysis_align_t_controls.csv"
    out.to_csv(path, index=False)

    print("\n" + out[["macro_topic", "n_pairs", "align_T", "label_null_mean",
                      "delta_vs_label_null", "q_label_BH", "gradacion",
                      "align_T_lto", "sign_null_mean_lto", "q_lto_BH"]].to_string(index=False))
    print(f"\nAlign_T medio (full): {out['align_T'].mean():.4f}")
    print(f"Align_T medio (LTO) : {out['align_T_lto'].mean():.4f}")
    print(f"LTO sobre azar (q<0,05): {(out['q_lto_BH'] < 0.05).sum()}/{len(out)}")
    print(f"Gradación: {out['gradacion'].value_counts().to_dict()}")
    print(f"-> {path}")


if __name__ == "__main__":
    main()
