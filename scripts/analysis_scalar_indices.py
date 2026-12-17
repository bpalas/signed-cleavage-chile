"""
scripts/analysis_scalar_indices.py
==================================
Contraste cuantitativo con índices escalares de la literatura (peer review
2026-11-29, mejora "contraste con Guo y Bro").

Por semestre:
  P_eig       lambda_max(A) / n  (polarización espectral escalar, en la línea de
              Guo et al. 2026; aquí normalizada por número de nodos)
  frac_neg    fracción de aristas negativas (indicador que Bro et al. 2026 usan
              para fechar el aumento de la polarización desde 2017-H2)
  POL, POL_e  de analysis_pol_size.csv
Reporta la correlación de cada índice con el tamaño de la red y su tendencia,
para mostrar qué diría un índice escalar y en qué se diferencia de la lectura
dimensional de la tesis.

Salida: results/analysis_scalar_indices.csv
Uso:    set PYTHONIOENCODING=utf-8 && python scripts/analysis_scalar_indices.py
"""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pandas as pd
from scipy.sparse.linalg import eigsh
from scipy.stats import mannwhitneyu, spearmanr

from signed_cleavage.data.mart import load_interactions
from signed_cleavage.graph.builder import build_snapshots, sparse_adjacency_matrix
from signed_cleavage.paths import RESULTS_DIR as RESULTS


def main() -> None:
    df = load_interactions()
    with contextlib.redirect_stdout(io.StringIO()):
        snaps = build_snapshots(df, window="semester", sign_rule="sum", k_min=3)
    rows = []
    for p in sorted(snaps):
        A, nodes = sparse_adjacency_matrix(snaps[p])
        n = A.shape[0]
        lam = float(eigsh(A.astype(float), k=1, which="LA", v0=np.ones(n) / np.sqrt(n))[0][0])
        rows.append({"period": p, "lambda_max": round(lam, 4), "P_eig": round(lam / n, 5)})
    d = pd.DataFrame(rows).merge(pd.read_csv(RESULTS / "analysis_pol_size.csv"), on="period")
    d = d.merge(pd.read_csv(RESULTS / "analysis_descriptives.csv")[["period", "frac_neg"]], on="period")
    d.to_csv(RESULTS / "analysis_scalar_indices.csv", index=False)
    t = np.arange(len(d))
    for c in ["lambda_max", "P_eig", "POL", "POL_e", "frac_neg"]:
        print(f"{c:10s} corr(n_aristas)={np.corrcoef(d[c], d['n_edges'])[0,1]:+.2f}  "
              f"corr(n_nodos)={np.corrcoef(d[c], d['n_nodes'])[0,1]:+.2f}  "
              f"Spearman(tiempo)={spearmanr(t, d[c])[0]:+.2f}")
    pre = d.loc[d.period < "2017-H2", "frac_neg"]; post = d.loc[d.period >= "2017-H2", "frac_neg"]
    print(f"frac_neg antes de 2017-H2 {pre.mean():.3f} vs desde 2017-H2 {post.mean():.3f}; "
          f"MW p={mannwhitneyu(pre, post, alternative='less').pvalue:.3f}")
    print(f"-> {RESULTS / 'analysis_scalar_indices.csv'}")


if __name__ == "__main__":
    main()
