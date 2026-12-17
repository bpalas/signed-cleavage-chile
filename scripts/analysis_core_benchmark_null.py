"""
scripts/analysis_core_benchmark_null.py
=======================================
Null por grado para el benchmark estructural del núcleo (Tab. 6.1, 2021-H2).


La Tab. 6.1 compara el subgrafo inducido por el núcleo organizador (40 nodos)
con el grafo completo: "diez veces más denso" y "frustración casi nula". Pero
(i) un subgrafo de nodos de grado alto es más denso por construcción, y
(ii) la frustración de la tabla se mide re-corriendo PCD sobre el subgrafo,
que puede dejar como neutrales a los nodos frustrados.

Aquí se compara el núcleo con:
  - NULL_GRADO: 1000 conjuntos del mismo tamaño, estratificados por decil de
    grado entre los nodos elegibles (no neutrales en PCD, deg >= 5);
  - TOP_GRADO : los |núcleo| nodos elegibles de mayor grado.
Métricas del subgrafo inducido:
  density        densidad
  frust_global   fracción de aristas que contradicen la partición GLOBAL de
                 PCD (sin re-optimizar; aristas con ambos extremos no neutrales)
  frust_propia   fracción de aristas que contradicen PCD re-corrido sobre el
                 subgrafo (la medida de la Tab. 6.1; 200 draws por costo)

Salida: results/analysis_core_benchmark_null.csv
Uso:    set PYTHONIOENCODING=utf-8 && python scripts/analysis_core_benchmark_null.py
"""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pandas as pd

from signed_cleavage.data.mart import load_interactions
from signed_cleavage.detectors.pcd import run_pcd
from signed_cleavage.graph.builder import build_snapshots, sparse_adjacency_matrix
from signed_cleavage.metrics.nulls import degree_stratified_sample
from signed_cleavage.metrics.structural import compute_structural_metrics
from signed_cleavage.paths import RESULTS_DIR as RESULTS

PERIOD, SEED, MIN_DEG = "2021-H2", 42, 5
N_NULL, N_NULL_PCD = 1000, 200
JUNK = {"0", "nan", ""}


def sub_metrics(A_full, idx: dict, x_glob: np.ndarray, nodes_sel, own: bool) -> dict:
    ii = np.array(sorted(idx[n] for n in nodes_sel))
    S = A_full[ii][:, ii].tocsr()
    n = len(ii)
    m = S.nnz // 2
    out = {"n": n, "m": m, "density": 2 * m / (n * (n - 1)) if n > 1 else np.nan}
    C = S.tocoo()
    xg = x_glob[ii]
    mask = (C.row < C.col) & (xg[C.row] != 0) & (xg[C.col] != 0)
    viol = np.where(xg[C.row[mask]] == xg[C.col[mask]], C.data[mask] < 0, C.data[mask] > 0)
    out["frust_global"] = float(viol.mean()) if mask.sum() else np.nan
    if own:
        with contextlib.redirect_stdout(io.StringIO()):
            res = run_pcd(S, [str(i) for i in ii], alpha=1.0, beta=0.01,
                          n_restarts=10, max_iter=50, seed=SEED)
            out["frust_propia"] = compute_structural_metrics(res.x, S)["frustration"]
    return out


def main() -> None:
    rng = np.random.default_rng(SEED)
    df = load_interactions()
    with contextlib.redirect_stdout(io.StringIO()):
        G = build_snapshots(df, window="semester", sign_rule="sum", k_min=3)[PERIOD]
    A, nodes = sparse_adjacency_matrix(G)
    A = A.tocsr()
    idx = {n: i for i, n in enumerate(nodes)}

    sc = pd.read_csv(RESULTS / "stage2_nucleus" / "H03_node_scores.csv")
    sp = sc[sc["period"] == PERIOD].set_index("actor")
    x = np.array([sp.loc[n, "block"] if n in sp.index else 0 for n in nodes])

    plane = pd.read_csv(RESULTS / "core_plane_temporal.csv")
    plane = plane[plane["period"] == PERIOD]
    core = [a for a in plane.loc[plane["rol_plano"] == "nucleo_organizador", "actor"]
            if a in idx]
    deg = pd.Series(np.asarray((abs(A) > 0).sum(axis=1)).ravel(), index=nodes)
    elig = [n for n in nodes if x[idx[n]] != 0 and deg[n] >= MIN_DEG and str(n) not in JUNK]
    pool = deg.loc[elig]
    top = list(pool.sort_values(ascending=False).index[:len(core)])

    rows = [{"grupo": "completo", **sub_metrics(A, idx, x, nodes, own=False)},
            {"grupo": "nucleo", **sub_metrics(A, idx, x, core, own=True)},
            {"grupo": "top_grado", **sub_metrics(A, idx, x, top, own=True)}]

    null = []
    for k in range(N_NULL):
        s = degree_stratified_sample(pool, core, rng)
        null.append(sub_metrics(A, idx, x, s, own=(k < N_NULL_PCD)))
    nd = pd.DataFrame(null)
    for q, name in [(nd.mean(numeric_only=True), "null_grado_media"),
                    (nd.quantile(0.025, numeric_only=True), "null_grado_q025"),
                    (nd.quantile(0.975, numeric_only=True), "null_grado_q975")]:
        rows.append({"grupo": name, **q.to_dict()})

    c = rows[1]
    p_dens = (np.sum(nd["density"] >= c["density"]) + 1) / (len(nd) + 1)
    p_fg = (np.sum(nd["frust_global"] <= c["frust_global"]) + 1) / (len(nd) + 1)
    fp = nd["frust_propia"].dropna()
    p_fp = (np.sum(fp <= c["frust_propia"]) + 1) / (len(fp) + 1)
    rows.append({"grupo": "p_valor_nucleo_vs_null", "density": p_dens,
                 "frust_global": p_fg, "frust_propia": p_fp})

    out = pd.DataFrame(rows)
    path = RESULTS / "analysis_core_benchmark_null.csv"
    out.to_csv(path, index=False)
    print(out.round(4).to_string(index=False))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
