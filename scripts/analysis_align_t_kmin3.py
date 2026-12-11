"""
scripts/analysis_align_t_kmin3.py
=================================
Sensibilidad de Align_T al umbral de interacciones por (tema, par)
(revisión 2026-12-10, PR-03-align-particion).

analysis_align_t_controls.py usa UNA partición de la red agregada 2014–2026
(PCD con k_min = 3 por par, igual que los snapshots) y pares temáticos con
k_min = 2 interacciones por (tema, par). Aquí se repite el cálculo con
k_min = 3 por (tema, par), el mismo umbral de la red, y se deja k_min = 2 como
referencia (debe reproducir analysis_align_t_controls.csv).

Para cada k_min ∈ {2, 3} y cada uno de los 15 temas de la tesis (definidos con
k_min = 2 y >= 50 pares):
  align_T             partición global
  align_T_lto         partición leave-topic-out x_{-T}
  sign_null_mean_lto  null de permutación de signos (1000), p unilateral, q BH
  n_pairs_topic       pares del tema; ge50 indica si el tema seguiría
                      cumpliendo el mínimo de 50 pares con ese k_min

Salida: results/analysis_align_t_kmin3.csv
Uso:    python scripts/analysis_align_t_kmin3.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

from signed_cleavage.metrics.alignment import align_T_from_pairs, topic_pair_table
from signed_cleavage.metrics.alignment_lto import (MIN_EDGES_TOPIC, global_partition, load_macro,
                                         lto_align, lto_partitions, valid_topics)
from signed_cleavage.paths import RESULTS_DIR as RESULTS

N_PERM, SEED = 1000, 42
K_MINS = (2, 3)


def main() -> None:
    df, df_macro = load_macro()
    topics = valid_topics(df_macro, k_min_topic=2)
    print(f"{len(topics)} temas (definidos con k_min=2)")
    x_full = global_partition(df)
    x_lto = lto_partitions(df, topics)

    parts = []
    for k in K_MINS:
        pairs = topic_pair_table(df_macro, k_min=k)
        pairs = pairs[pairs["topic"].isin(topics)]
        full = align_T_from_pairs(pairs, x_full)
        d = lto_align(pairs, x_lto, topics, n_perm=N_PERM, seed=SEED)
        d.insert(0, "k_min_topic", k)
        d["align_T"] = d.macro_topic.map(lambda t: full.get(t, (np.nan, 0))[0])
        d["ge50"] = d.n_pairs_topic >= MIN_EDGES_TOPIC
        d["q_lto_BH"] = false_discovery_control(d.p_lto_one_sided, method="bh")
        parts.append(d)
    out = pd.concat(parts, ignore_index=True)

    ref = pd.read_csv(RESULTS / "analysis_align_t_controls.csv").set_index("macro_topic")
    k2 = out[out.k_min_topic == 2].set_index("macro_topic")
    print(f"k_min=2 reproduce controls: máx |Δ align_T_lto| = "
          f"{(k2.align_T_lto - ref.align_T_lto).abs().max():.4f}, "
          f"máx |Δ align_T| = {(k2.align_T - ref.align_T).abs().max():.4f}")

    out.to_csv(RESULTS / "analysis_align_t_kmin3.csv", index=False)
    print(out.round(3).to_string(index=False))
    for k, g in out.groupby("k_min_topic"):
        rho = g.set_index("macro_topic").align_T_lto.rank().corr(
            k2.align_T_lto.rank()) if k != 2 else 1.0
        print(f"k_min={k}: pares {g.n_pairs_topic.sum()}, temas >=50 pares {g.ge50.sum()}/15, "
              f"Align_T LTO medio {g.align_T_lto.mean():.3f} vs null {g.sign_null_mean_lto.mean():.3f}, "
              f"global {g.align_T.mean():.3f}, q<0,05 {(g.q_lto_BH < 0.05).sum()}/15, "
              f"rho Spearman vs k=2 {rho:.2f}")


if __name__ == "__main__":
    main()
