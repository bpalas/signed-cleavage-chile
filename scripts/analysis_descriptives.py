"""
scripts/analysis_descriptives.py
================================
Descriptivos de la red signada por periodo (re-review 2026-11-29, N6; rúbrica
ítem 6: "distribución del grafo signado").

Salidas:
  results/analysis_descriptives.csv        periodo, nodos, aristas, fracción
                                           negativa, grado medio y máximo
  results/analysis_degree_distribution.csv grado de cada nodo por periodo

Uso: set PYTHONIOENCODING=utf-8 && python scripts/analysis_descriptives.py
"""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pandas as pd

from signed_cleavage.data.mart import load_interactions
from signed_cleavage.graph.builder import build_snapshots, sparse_adjacency_matrix
from signed_cleavage.paths import RESULTS_DIR as RESULTS


def main() -> None:
    df = load_interactions()
    with contextlib.redirect_stdout(io.StringIO()):
        snaps = build_snapshots(df, window="semester", sign_rule="sum", k_min=3)
    rows, degs = [], []
    for p in sorted(snaps):
        A, nodes = sparse_adjacency_matrix(snaps[p])
        C = A.tocoo()
        up = C.row < C.col
        deg = np.asarray((abs(A) > 0).sum(axis=1)).ravel()
        rows.append({"period": p, "n_nodes": len(nodes), "n_edges": int(up.sum()),
                     "frac_neg": round(float((C.data[up] < 0).mean()), 4),
                     "mean_degree": round(float(deg.mean()), 3), "max_degree": int(deg.max())})
        degs += [{"period": p, "degree": int(k)} for k in deg]
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "analysis_descriptives.csv", index=False)
    pd.DataFrame(degs).to_csv(RESULTS / "analysis_degree_distribution.csv", index=False)
    print(d.to_string(index=False))
    print(f"fracción negativa: {d.frac_neg.min():.2f}–{d.frac_neg.max():.2f} (media {d.frac_neg.mean():.2f}); "
          f"corr con año: {np.corrcoef(range(len(d)), d.frac_neg)[0, 1]:.2f}")


if __name__ == "__main__":
    main()
