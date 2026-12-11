"""
analysis_kappa.py
=================
Unidimensionalidad espectral kappa = 1 - lambda_2^+/lambda_1 sobre los 25
snapshots semestrales, con d_eff (entropia espectral) y un null de permutacion
de signos para marcar periodos significativamente multidimensionales (kappa
por debajo del q05 del null).

Reproduce el aparato dimensional del Cap. 2 (lente espectral) sobre los datos
de la tesis. Salida: results/analysis_kappa.csv + figura.

Uso:  python scripts/analysis_kappa.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

from signed_cleavage.data.loader import load_edges
from signed_cleavage.graph.builder import build_snapshots, sparse_adjacency_matrix
from signed_cleavage.metrics.temporal import compute_kappa, compute_d_eff

RESULTS = ROOT / "results"
PARQUET = RESULTS / "stage0_clean.parquet"
SEED = 42
B_NULL = 500   # permutaciones de signo por periodo


def _kappa_null(A_s, rng, B: int = B_NULL) -> np.ndarray:
    # WHY: permutar SOLO los signos preserva topologia y proporcion de signos;
    # da la distribucion de kappa bajo "sin estructura dimensional especifica"
    coo = A_s.tocoo()
    mask = coo.row < coo.col
    rows, cols, data = coo.row[mask], coo.col[mask], coo.data[mask]
    from scipy.sparse import csr_matrix
    n = A_s.shape[0]
    out = np.empty(B)
    for b in range(B):
        perm = rng.permutation(data)
        A = csr_matrix((np.concatenate([perm, perm]),
                        (np.concatenate([rows, cols]), np.concatenate([cols, rows]))),
                       shape=(n, n))
        out[b] = compute_kappa(A)
    return out


def main():
    df = pd.read_parquet(PARQUET) if PARQUET.exists() else load_edges()
    snapshots = build_snapshots(df, window="semester", sign_rule="sum", k_min=3)

    rng = np.random.default_rng(SEED)
    rows = []
    for period in sorted(snapshots):
        G = snapshots[period]
        if G.number_of_nodes() < 5 or G.number_of_edges() < 5:
            continue
        A_s, nodes = sparse_adjacency_matrix(G)
        kappa = compute_kappa(A_s)
        d_eff = compute_d_eff(A_s)
        null = _kappa_null(A_s, rng)
        q05 = float(np.quantile(null, 0.05))
        rows.append({
            "period": period, "n_nodes": G.number_of_nodes(),
            "n_edges": G.number_of_edges(),
            "kappa": round(kappa, 4), "d_eff": round(d_eff, 4),
            "kappa_null_q05": round(q05, 4),
            "multidim": bool(kappa < q05),   # significativamente multidimensional
        })

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "analysis_kappa.csv", index=False)

    mean_k = out["kappa"].mean()
    print(out.to_string(index=False))
    print(f"\nkappa media = {mean_k:.3f}")
    low = out.nsmallest(5, "kappa")[["period", "kappa", "d_eff", "multidim"]]
    print("\n5 periodos menos unidimensionales (mas multidimensionales):")
    print(low.to_string(index=False))
    print(f"\nperiodos significativamente multidimensionales (kappa<q05): "
          f"{out[out['multidim']]['period'].tolist()}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 3.2))
        ax.plot(out["period"], out["kappa"], "-o", ms=4, label=r"$\kappa$")
        ax.axhline(mean_k, ls="--", c="gray", lw=0.8, label="media")
        ax.scatter(out[out["multidim"]]["period"], out[out["multidim"]]["kappa"],
                   c="crimson", zorder=5, label="multidim. (p<0.05)")
        ax.set_ylabel(r"$\kappa = 1-\lambda_2/\lambda_1$")
        ax.tick_params(axis="x", rotation=90, labelsize=7)
        ax.legend(fontsize=8)
        fig.tight_layout()
        (ROOT / "figures").mkdir(exist_ok=True)
        fig.savefig(ROOT / "figures" / "fig_kappa.png", dpi=150)
        print(f"\nfigura -> figures/fig_kappa.png")
    except Exception as e:
        print(f"[fig omitida: {e}]")


if __name__ == "__main__":
    main()
