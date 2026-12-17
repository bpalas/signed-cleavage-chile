"""
scripts/check_pcd_rerun.py
==========================
Diagnóstico: re-ejecución de todo lo que depende de PCD.

Las particiones PCD guardadas en results/stage2_nucleus/H03_node_scores.csv son
anteriores al arreglo de la búsqueda local (PR #12, 5 dic). Este script vuelve a
correr PCD con los parámetros de run.py (alpha=1, beta=0.01, 10 reinicios,
semilla 42) sobre las 25 redes semestrales y compara, periodo a periodo, la
partición nueva con la guardada:

  agree_all      fracción de nodos con la misma etiqueta {-1,0,+1}
                 (tras alinear el signo global de los bloques)
  agree_nonneut  ídem, solo nodos no neutrales en ambas
  nmi            información mutua normalizada
  obj_old/new    objetivo PCD de cada partición sobre la misma A
  pol_e_old/new  polarización por arista (ec. 5.8) de cada partición

Si las particiones coinciden (o la nueva solo mejora el objetivo sin cambiar
los bloques), las cifras de la tesis no requieren re-ejecución.

Salida: results/check_pcd_rerun.csv
Uso:    python scripts/check_pcd_rerun.py
"""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pandas as pd
from sklearn.metrics import normalized_mutual_info_score

from signed_cleavage.data.mart import load_interactions
from signed_cleavage.detectors.pcd import run_pcd
from signed_cleavage.metrics.structural import polarization_per_edge as pol_e
from signed_cleavage.graph.builder import build_snapshots, sparse_adjacency_matrix
from signed_cleavage.paths import RESULTS_DIR as RESULTS

ALPHA, BETA, N_RESTARTS, MAX_ITER, SEED = 1.0, 0.01, 10, 50, 42


def pcd_objective(A, x: np.ndarray) -> float:
    """f(x) de la ec. 5.1 con alpha=1: x'Ax/2 - beta * sum |S_m|^2."""
    x = x.astype(float)
    quad = float(x @ (A @ x)) / 2
    return quad - BETA * (np.sum(x == 1) ** 2 + np.sum(x == -1) ** 2)




def main() -> None:
    df = load_interactions()
    with contextlib.redirect_stdout(io.StringIO()):
        snaps = build_snapshots(df, window="semester", sign_rule="sum", k_min=3)
    old = pd.read_csv(RESULTS / "stage2_nucleus" / "H03_node_scores.csv")

    rows = []
    for period, G in snaps.items():
        if G.number_of_nodes() < 5:
            continue
        A, nodes = sparse_adjacency_matrix(G)
        A = A.tocsr()
        op = old[old["period"] == period].set_index("actor")["block"]
        x_old = np.array([op.get(n, 0) for n in nodes], dtype=int)
        with contextlib.redirect_stdout(io.StringIO()):
            res = run_pcd(A, nodes, alpha=ALPHA, beta=BETA,
                          n_restarts=N_RESTARTS, max_iter=MAX_ITER, seed=SEED)
        x_new = np.asarray(res.x, dtype=int)
        # alinear el signo global de los bloques
        if np.sum(x_new == x_old) < np.sum(-x_new == x_old):
            x_new = -x_new
        nn = (x_old != 0) & (x_new != 0)
        rows.append({
            "period": period,
            "n_nodes": len(nodes),
            "missing_old": int(sum(n not in op.index for n in nodes)),
            "agree_all": float(np.mean(x_new == x_old)),
            "agree_nonneut": float(np.mean(x_new[nn] == x_old[nn])) if nn.any() else np.nan,
            "nmi": normalized_mutual_info_score(x_old, x_new),
            "neutral_old": int(np.sum(x_old == 0)),
            "neutral_new": int(np.sum(x_new == 0)),
            "obj_old": pcd_objective(A, x_old),
            "obj_new": pcd_objective(A, x_new),
            "pol_e_old": pol_e(A, x_old),
            "pol_e_new": pol_e(A, x_new),
        })
        r = rows[-1]
        print(f"{period}  n={r['n_nodes']:4d}  agree={r['agree_all']:.3f}  "
              f"nmi={r['nmi']:.3f}  obj {r['obj_old']:.1f}->{r['obj_new']:.1f}  "
              f"POL_e {r['pol_e_old']:.3f}->{r['pol_e_new']:.3f}", flush=True)

    out = pd.DataFrame(rows)
    path = RESULTS / "check_pcd_rerun.csv"
    out.to_csv(path, index=False)
    print(out[["agree_all", "agree_nonneut", "nmi"]].describe().round(3))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
