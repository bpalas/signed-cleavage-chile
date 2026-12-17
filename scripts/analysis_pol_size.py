"""
scripts/analysis_pol_size.py
============================
¿Mide POL polarización o tamaño? (peer review 2026-11-22, mayor M9)

POL = xᵀAx/|S| (Aronsson 2025) escala con el grado medio de los nodos no
neutrales y, por tanto, con el volumen de cada snapshot. Aquí se reporta, por
periodo, POL junto a la polarización por arista POL_e = xᵀAx/(2 m_S)
(signed_cleavage.metrics.structural.polarization_per_edge) y su correlación con el
tamaño de la red.

Entradas: data/mart/signed_network.parquet, stage2_nucleus/H03_node_scores.csv,
          stage1_detection/H01_benchmark.csv
Salida:   results/analysis_pol_size.csv
Uso:      set PYTHONIOENCODING=utf-8 && python scripts/analysis_pol_size.py
"""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pandas as pd

from signed_cleavage.data.mart import load_interactions
from signed_cleavage.graph.builder import build_snapshots, sparse_adjacency_matrix
from signed_cleavage.metrics.structural import polarization_per_edge
from signed_cleavage.paths import RESULTS_DIR as RESULTS


def main() -> None:
    df = load_interactions()
    with contextlib.redirect_stdout(io.StringIO()):
        snaps = build_snapshots(df, window="semester", sign_rule="sum", k_min=3)
    sc = pd.read_csv(RESULTS / "stage2_nucleus" / "H03_node_scores.csv")
    h01 = pd.read_csv(RESULTS / "stage1_detection" / "H01_benchmark.csv").set_index("period")

    rows = []
    for p in sorted(snaps):
        A, nodes = sparse_adjacency_matrix(snaps[p])
        s = sc[sc["period"] == p].set_index("actor")
        x = np.array([s.loc[n, "block"] if n in s.index else 0 for n in nodes])
        rows.append({"period": p, "n_nodes": len(nodes), "n_edges": A.nnz // 2,
                     "frac_no_neutral": round(float((x != 0).mean()), 4),
                     "POL": h01.loc[p, "pcd_POL"],
                     "POL_e": round(polarization_per_edge(A, x), 4),
                     "CC_neg": h01.loc[p, "pcd_CC_neg"]})
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "analysis_pol_size.csv", index=False)
    print(d.to_string(index=False))
    for col in ["POL", "POL_e", "CC_neg"]:
        print(f"corr({col}, n_edges) = {np.corrcoef(d[col], d['n_edges'])[0, 1]:.3f}   "
              f"corr({col}, n_nodes) = {np.corrcoef(d[col], d['n_nodes'])[0, 1]:.3f}")
    print(f"POL_e: rango [{d['POL_e'].min():.2f}, {d['POL_e'].max():.2f}], media {d['POL_e'].mean():.2f}")
    print(f"-> {RESULTS / 'analysis_pol_size.csv'}")


if __name__ == "__main__":
    main()
