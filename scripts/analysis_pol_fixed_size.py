"""
scripts/analysis_pol_fixed_size.py
==================================
POL_e a tamaño fijo (insumo de analysis_pol_trend.py).

POL_e disminuye con el número de aristas (r = -0,60), y el tamaño crece con el
tiempo, así que la serie cruda puede esconder una tendencia. En vez de
controlar por regresión, aquí se iguala el tamaño: cada periodo con al menos
M aristas se submuestrea a M aristas al azar (sin reemplazo), se re-corre PCD
con los parámetros de la tesis y se calcula POL_e. Se promedian R submuestras
por periodo.

Con ``--nodes N`` además se topa el número de nodos activos de la submuestra
en N (``signed_cleavage.graph.subsample.subsample_edges_node_cap``). Sin ese tope, los
nodos activos de la submuestra de M aristas crecen con el n del semestre (la
densidad 2M/n_activos baja en los semestres grandes) y POL_e@M correlaciona
con n_nodos. N = 265 para M = 600 es el menor tope (rejilla 250, 265, 280)
con submuestreo factible en todos los semestres; se fijó con 30 réplicas de
prueba, sin calcular POL_e. Una réplica no factible se redibuja (se reporta
el número de redibujos).

Corridas declaradas (las tres se usan en analysis_pol_trend.py):
    python scripts/analysis_pol_fixed_size.py 600 40              # principal
    python scripts/analysis_pol_fixed_size.py 600 40 --nodes 265  # tope de nodos
    python scripts/analysis_pol_fixed_size.py 290 50              # M = 290 (sensibilidad)

Salida: results/analysis_pol_fixed_size_M{M}.csv
        results/analysis_pol_fixed_size_M{M}_N{N}.csv  (con --nodes)
"""

from __future__ import annotations

import argparse
import contextlib
import io

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from signed_cleavage.data.mart import load_interactions
from signed_cleavage.detectors.pcd import run_pcd
from signed_cleavage.graph.builder import build_snapshots, sparse_adjacency_matrix
from signed_cleavage.graph.subsample import (n_active_nodes, subsample_edges,
                                   subsample_edges_node_cap)
from signed_cleavage.metrics.structural import polarization_per_edge as pol_e
from signed_cleavage.metrics.trend import mann_kendall
from signed_cleavage.paths import RESULTS_DIR as RESULTS

SEED = 42
MAX_REDRAWS_PER_REP = 20


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("M", nargs="?", type=int, default=600)
    ap.add_argument("R", nargs="?", type=int, default=50)
    ap.add_argument("--nodes", type=int, default=None,
                    help="tope de nodos activos de la submuestra")
    args = ap.parse_args()
    M, R, N = args.M, args.R, args.nodes

    rng = np.random.default_rng(SEED)
    df = load_interactions()
    with contextlib.redirect_stdout(io.StringIO()):
        snaps = build_snapshots(df, window="semester", sign_rule="sum", k_min=3)
    rows = []
    for k, (period, G) in enumerate(snaps.items()):
        A, nodes = sparse_adjacency_matrix(G)
        C = A.tocoo()
        up = C.row < C.col
        r, c, s = C.row[up], C.col[up], C.data[up]
        if len(s) < M:
            continue
        vals, negs, act = [], [], []
        redraws = 0
        for _ in range(R):
            if N is None:
                pick = subsample_edges(len(s), M, rng)
            else:
                pick = None
                for _try in range(MAX_REDRAWS_PER_REP):
                    pick = subsample_edges_node_cap(r, c, M, N, rng)
                    if pick is not None:
                        break
                    redraws += 1
                if pick is None:
                    raise RuntimeError(f"{period}: M={M} infactible con N={N}")
            rr, cc, ss = r[pick], c[pick], s[pick]
            B = csr_matrix((np.r_[ss, ss], (np.r_[rr, cc], np.r_[cc, rr])), shape=A.shape)
            with contextlib.redirect_stdout(io.StringIO()):
                x = run_pcd(B, nodes, alpha=1.0, beta=0.01, n_restarts=10,
                            max_iter=50, seed=SEED).x
            vals.append(pol_e(B, x))
            negs.append(float(np.mean(ss < 0)))
            act.append(n_active_nodes(rr, cc))
        rows.append({"period": period, "t": k, "n_edges": len(s),
                     "n_nodes": G.number_of_nodes(),
                     "POL_e_M": float(np.mean(vals)), "POL_e_M_sd": float(np.std(vals)),
                     "frac_neg": float(np.mean(negs)),
                     "n_active_M": float(np.mean(act)), "redraws": redraws})
        print(f"{period} m={len(s):5d} n={G.number_of_nodes():4d} "
              f"activos={rows[-1]['n_active_M']:6.1f}  POL_e@{M}={rows[-1]['POL_e_M']:.3f}",
              flush=True)
    out = pd.DataFrame(rows)
    mk = mann_kendall(out["POL_e_M"].to_numpy())
    print(f"\n{len(out)} periodos con >= {M} aristas | tau={mk.tau:.3f} "
          f"p={mk.p:.4f} (Hamed-Rao p={mk.p_hr:.4f}) | "
          f"corr(POL_e@M, n_nodos)={np.corrcoef(out.POL_e_M, out.n_nodes)[0, 1]:.2f}")
    tag = f"M{M}" if N is None else f"M{M}_N{N}"
    path = RESULTS / f"analysis_pol_fixed_size_{tag}.csv"
    out.to_csv(path, index=False)
    print(f"-> {path}")


if __name__ == "__main__":
    main()
