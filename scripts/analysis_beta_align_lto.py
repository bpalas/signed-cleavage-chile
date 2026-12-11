"""
scripts/analysis_beta_align_lto.py
==================================
Sensibilidad de Cl2 a beta con la partición leave-topic-out (revisión
2026-12-10, PR-03-align-particion).

analysis_beta_clauses.py mide Cl2 con la partición GLOBAL de la red agregada
(la que la propia tesis descarta por circular). Aquí, para beta en
{0.005, 0.01, 0.05}, se re-estima x_{-T} con PCD sin las interacciones de cada
tema y se mide Align_T(T) contra un null de 1000 permutaciones de signos
dentro de T (mismo protocolo que analysis_align_t_controls.py; k_min = 2 por
(tema, par), k_min = 3 en la red). Con beta = 0.01 debe reproducir
align_T_lto de analysis_align_t_controls.csv.

Salida: results/analysis_beta_align_lto.csv (por beta y tema + fila resumen
        por beta con macro_topic = "_media")
Uso:    python scripts/analysis_beta_align_lto.py
"""

from __future__ import annotations

import pandas as pd
from scipy.stats import false_discovery_control

from signed_cleavage.metrics.alignment import topic_pair_table
from signed_cleavage.metrics.alignment_lto import load_macro, lto_align, lto_partitions, valid_topics
from signed_cleavage.paths import RESULTS_DIR as RESULTS

N_PERM, SEED, K_MIN_TOPIC = 1000, 42, 2
BETAS = [0.005, 0.01, 0.05]


def main() -> None:
    df, df_macro = load_macro()
    topics = valid_topics(df_macro, k_min_topic=K_MIN_TOPIC)
    pairs = topic_pair_table(df_macro, k_min=K_MIN_TOPIC)
    pairs = pairs[pairs["topic"].isin(topics)]
    parts = []
    for b in BETAS:
        d = lto_align(pairs, lto_partitions(df, topics, beta=b), topics,
                      n_perm=N_PERM, seed=SEED)
        d.insert(0, "beta", b)
        d["q_lto_BH"] = false_discovery_control(d.p_lto_one_sided, method="bh")
        parts.append(d)
        parts.append(pd.DataFrame([{
            "beta": b, "macro_topic": "_media", "align_T_lto": d.align_T_lto.mean(),
            "sign_null_mean_lto": d.sign_null_mean_lto.mean(),
            "n_pairs_lto": d.n_pairs_lto.mean(),
            "q_lto_BH": int((d.q_lto_BH < 0.05).sum())}]))   # en la fila resumen: nº temas con q<0,05
        print(f"beta={b}: Align_T LTO {d.align_T_lto.mean():.3f} vs null "
              f"{d.sign_null_mean_lto.mean():.3f}; q<0,05 en {(d.q_lto_BH < 0.05).sum()}/{len(d)}; "
              f"rango {d.align_T_lto.min():.3f}-{d.align_T_lto.max():.3f}", flush=True)
    out = pd.concat(parts, ignore_index=True)
    ref = pd.read_csv(RESULTS / "analysis_align_t_controls.csv").set_index("macro_topic")
    b01 = out[(out.beta == 0.01) & (out.macro_topic != "_media")].set_index("macro_topic")
    print(f"beta=0.01 reproduce controls: máx |Δ| = "
          f"{(b01.align_T_lto - ref.align_T_lto).abs().max():.4f}")
    out.to_csv(RESULTS / "analysis_beta_align_lto.csv", index=False)


if __name__ == "__main__":
    main()
