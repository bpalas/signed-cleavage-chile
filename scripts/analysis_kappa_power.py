"""
scripts/analysis_kappa_power.py
===============================
Potencia del test de unidimensionalidad (plan de defensa, punto 4).

La tesis lee kappa = 1 - lambda_2^+ / lambda_1 contra un null de "un solo eje
+ ruido" (rank_one_noise_null) y concluye que el espectro es compatible con un
eje dominante. Eso es ausencia de evidencia: falta saber si el test habría
detectado un segundo eje de existir. Aquí se planta uno.

Modelo de dos ejes, por periodo, con la topología observada:
  x1 = sgn(u_1) (eje dominante observado)
  x2 = bipartición con correlación rho con x1 (se invierte una fracción
       (1 - rho)/2 de x1 al azar; rho = 0 -> eje ortogonal)
  cada arista sigue el eje 2 con probabilidad w y el eje 1 con 1 - w:
       s_ij = x2_i x2_j  ó  x1_i x1_j
  luego se invierte al azar una fracción de aristas igual a la frustración
  observada respecto de x1 (el mismo ruido que el null).

Potencia = fracción de redes de dos ejes cuyo kappa cae bajo el percentil 5
del null de un eje del mismo periodo (el criterio de la tesis).

Salida: results/analysis_kappa_power.csv (por periodo × w × rho)
Uso:    python scripts/analysis_kappa_power.py [N_NULL] [N_PLANT]
"""

from __future__ import annotations

import contextlib
import io
import sys

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from signed_cleavage.data.mart import load_interactions
from signed_cleavage.graph.builder import build_snapshots, sparse_adjacency_matrix
from signed_cleavage.metrics.temporal import _principal_eigvec, compute_kappa, rank_one_noise_null
from signed_cleavage.paths import RESULTS_DIR as RESULTS

SEED = 42
WEIGHTS = [0.1, 0.2, 0.3, 0.4, 0.5]
RHOS = [0.0, 0.5]


def two_axis(A, w: float, rho: float, rng) -> csr_matrix:
    C = A.tocoo()
    m = C.row < C.col
    r, c, d = C.row[m], C.col[m], C.data[m]
    x1 = np.sign(_principal_eigvec(A))
    x1[x1 == 0] = 1
    frust = float(np.mean(np.sign(d) != x1[r] * x1[c]))
    x2 = np.where(rng.random(len(x1)) < (1 - rho) / 2, -x1, x1)
    use2 = rng.random(len(r)) < w
    s = np.where(use2, x2[r] * x2[c], x1[r] * x1[c])
    s = np.where(rng.random(len(s)) < frust, -s, s)
    return csr_matrix((np.r_[s, s], (np.r_[r, c], np.r_[c, r])), shape=C.shape)


def main() -> None:
    n_null = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    n_plant = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    rng = np.random.default_rng(SEED)
    df = load_interactions()
    with contextlib.redirect_stdout(io.StringIO()):
        snaps = build_snapshots(df, window="semester", sign_rule="sum", k_min=3)

    rows = []
    for period, G in snaps.items():
        if G.number_of_nodes() < 5:
            continue
        A, _ = sparse_adjacency_matrix(G)
        A = A.tocsr().astype(float)
        k_obs = compute_kappa(A)
        null = np.array([compute_kappa(rank_one_noise_null(A, rng)) for _ in range(n_null)])
        q05 = float(np.quantile(null, 0.05))
        for rho in RHOS:
            for w in WEIGHTS:
                ks = np.array([compute_kappa(two_axis(A, w, rho, rng)) for _ in range(n_plant)])
                rows.append({"period": period, "n_edges": A.nnz // 2, "rho": rho, "w": w,
                             "kappa_obs": k_obs, "null_mean": float(null.mean()),
                             "null_q05": q05, "plant_mean": float(ks.mean()),
                             "power": float(np.mean(ks < q05))})
        print(f"{period}: kappa={k_obs:.3f} null q05={q05:.3f} | power(w=.3,rho=0)="
              f"{[r['power'] for r in rows if r['period']==period and r['w']==0.3 and r['rho']==0][0]:.2f}",
              flush=True)

    out = pd.DataFrame(rows)
    path = RESULTS / "analysis_kappa_power.csv"
    out.to_csv(path, index=False)
    print("\nPotencia media sobre periodos (filas: w, columnas: rho)")
    print(out.pivot_table(index="w", columns="rho", values="power", aggfunc="mean").round(2))
    print("\nPeriodos con potencia >= 0,8")
    print(out.pivot_table(index="w", columns="rho", values="power",
                          aggfunc=lambda s: int((s >= 0.8).sum())))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
