"""
scripts/analysis_kappa_rank1_null.py
====================================
Significancia de la multidimensionalidad: kappa observado frente a un null de
"un solo eje + ruido" (signed_cleavage.metrics.temporal.rank_one_noise_null; 500 por
periodo). Si kappa_obs < q05 del null, la segunda dimensión es más fuerte de lo
que produciría un conflicto unidimensional con el mismo ruido.

Salida: results/analysis_kappa_rank1_null.csv
Uso:    set PYTHONIOENCODING=utf-8 && python scripts/analysis_kappa_rank1_null.py
"""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pandas as pd

from signed_cleavage.data.mart import load_interactions
from signed_cleavage.graph.builder import build_snapshots, sparse_adjacency_matrix
from signed_cleavage.metrics.temporal import compute_kappa, rank_one_noise_null
from signed_cleavage.paths import RESULTS_DIR as RESULTS

N_NULL, SEED = 500, 42


def main() -> None:
    rng = np.random.default_rng(SEED)
    df = load_interactions()
    with contextlib.redirect_stdout(io.StringIO()):
        snaps = build_snapshots(df, window="semester", sign_rule="sum", k_min=3)
    rows = []
    for p in sorted(snaps):
        A, _ = sparse_adjacency_matrix(snaps[p])
        k = compute_kappa(A)
        null = np.array([compute_kappa(rank_one_noise_null(A, rng)) for _ in range(N_NULL)])
        rows.append({"period": p, "kappa": round(k, 4), "null_mean": round(float(null.mean()), 4),
                     "null_q05": round(float(np.quantile(null, 0.05)), 4),
                     "p_multidim": (np.sum(null <= k) + 1) / (N_NULL + 1)})
        print(f"{p}: kappa={k:.3f} null={null.mean():.3f} (q05 {np.quantile(null, .05):.3f}) p={rows[-1]['p_multidim']:.3f}")
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "analysis_kappa_rank1_null.csv", index=False)
    print(f"\nkappa medio {d.kappa.mean():.3f} vs null un-eje {d.null_mean.mean():.3f}; "
          f"multidimensional (p<0,05) en {(d.p_multidim < 0.05).sum()}/{len(d)}")


if __name__ == "__main__":
    main()
