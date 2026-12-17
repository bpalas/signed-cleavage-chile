"""
scripts/analysis_cl1_global.py
==============================
Test de Cl1 (antagónica) sobre la BIPARTICIÓN GLOBAL de PCD.

Hasta ahora Cl1 se apoyaba en la coherencia del núcleo.

Estadístico, por semestre: fracción de aristas frustradas entre nodos
asignados, Φ / |E_S| (Cap 2, §objeto-central), de la partición de PCD con los
parámetros del pipeline (alpha=1, beta=0.01, 10 reinicios, seed=42).

Null: rewiring signado que conserva k+ y k- de cada actor
(signed_cleavage.metrics.nulls.signed_rewire) y PCD RE-OPTIMIZADO sobre cada grafo nulo
con los mismos parámetros. Re-optimizar es necesario: con x fija, cualquier
rewiring frustra más por construcción. Conservar k+ y k- controla que la baja
frustración no se deba solo a que unos actores atacan y otros apoyan mucho.

p = (#{null <= obs} + 1) / (B + 1), unilateral; BH sobre los 25 semestres.

Salidas: results/analysis_cl1_global_replicas.csv (réplicas, reanudable)
         results/analysis_cl1_global.csv (por semestre)
Uso:     set PYTHONIOENCODING=utf-8 && python scripts/analysis_cl1_global.py [B]
"""

from __future__ import annotations

import contextlib
import io
import sys

import numpy as np
import pandas as pd
from scipy.sparse import triu
from scipy.stats import false_discovery_control

from signed_cleavage.data.mart import load_interactions
from signed_cleavage.detectors.pcd import run_pcd
from signed_cleavage.graph.builder import build_snapshots, sparse_adjacency_matrix
from signed_cleavage.metrics.nulls import signed_rewire
from signed_cleavage.parallel import run_tasks
from signed_cleavage.paths import RESULTS_DIR as RESULTS

B = int(sys.argv[1]) if len(sys.argv) > 1 else 1000   # n_perm preregistrado
SEED = 42
PCD = dict(alpha=1.0, beta=0.01, n_restarts=10, max_iter=50)

_MATS: dict = {}


def load_matrices() -> dict:
    df = load_interactions()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    with contextlib.redirect_stdout(io.StringIO()):
        snaps = build_snapshots(df, window="semester", sign_rule="sum", k_min=3)
    out = {}
    for p in sorted(snaps):
        G = snaps[p]
        if G.number_of_nodes() >= 5 and G.number_of_edges() >= 5:
            A, nodes = sparse_adjacency_matrix(G)
            out[p] = (A.tocsr().astype(float), nodes)
    return out


def frust_fraction(A, x) -> tuple[float, int]:
    """Φ/|E_S|: fracción de aristas entre nodos asignados que contradicen x."""
    C = triu(A, k=1).tocoo()
    x = np.asarray(x, dtype=float)
    keep = (x[C.row] != 0) & (x[C.col] != 0)
    s = C.data[keep] * x[C.row[keep]] * x[C.col[keep]]
    return (float(np.mean(s < 0)) if len(s) else np.nan), int(len(s))


def init() -> None:
    _MATS.update(load_matrices())


def job(task) -> dict:
    p, rep = task
    A, nodes = _MATS[p]
    pi = sorted(_MATS).index(p)
    rng = np.random.default_rng([SEED, pi, rep])
    R = signed_rewire(A, rng)
    res = run_pcd(R, nodes, seed=int(rng.integers(2**31)), **PCD)
    f, m = frust_fraction(R, res.x)
    return {"period": p, "rep": rep, "frust_null": f, "n_ES_null": m,
            "n_VS_null": int((np.asarray(res.x) != 0).sum())}


def main() -> None:
    mats = load_matrices()
    obs = []
    for p, (A, nodes) in mats.items():
        res = run_pcd(A, nodes, seed=SEED, **PCD)
        f, m = frust_fraction(A, res.x)
        obs.append({"period": p, "frust_obs": f, "n_ES": m,
                    "n_VS": int((np.asarray(res.x) != 0).sum())})
    obs = pd.DataFrame(obs)

    tasks = [(p, r) for p in mats for r in range(B)]
    # resume=False: las réplicas dependen del corpus; reanudar tras un cambio de
    # datos mezclaría nulls viejos con el observado nuevo.
    rep = run_tasks(job, tasks, out_path=RESULTS / "analysis_cl1_global_replicas.csv",
                    initializer=init, resume=False)

    rows = []
    for _, o in obs.iterrows():
        nl_all = rep.loc[rep["period"] == o["period"], "frust_null"].to_numpy()
        nl = nl_all[~np.isnan(nl_all)]
        # Sin aristas en E_S el estadístico no está definido: p = NaN, no p mínimo.
        ok = len(nl) > 0 and not np.isnan(o["frust_obs"])
        rows.append({**o.to_dict(),
                     "frust_null_mean": nl.mean() if len(nl) else np.nan,
                     "frust_null_q05": np.quantile(nl, 0.05) if len(nl) else np.nan,
                     "B": len(nl), "B_nan": len(nl_all) - len(nl),
                     "p": (np.sum(nl <= o["frust_obs"]) + 1) / (len(nl) + 1) if ok else np.nan})
    d = pd.DataFrame(rows)
    d["q_BH"] = np.nan
    ok = d["p"].notna()
    if ok.any():
        d.loc[ok, "q_BH"] = false_discovery_control(d.loc[ok, "p"], method="bh")
    d.round(4).to_csv(RESULTS / "analysis_cl1_global.csv", index=False)
    print(d[["period", "n_VS", "n_ES", "frust_obs", "frust_null_mean", "p", "q_BH"]]
          .round(3).to_string(index=False))
    print(f"\nfrustración media obs {d.frust_obs.mean():.3f} vs null {d.frust_null_mean.mean():.3f}; "
          f"p<0,05 en {(d.p < .05).sum()}/{len(d)}; q<0,05 en {(d.q_BH < .05).sum()}/{len(d)}")


if __name__ == "__main__":
    main()
