"""
scripts/analysis_core_validation_temporal.py
============================================
Validación estructural del núcleo organizador en los 25 periodos
(re-review 2026-11-29, N4). Antes solo existía para 2021-H2.

Por periodo:
  (a) Benchmark contra null por grado (como analysis_core_benchmark_null.py,
      sin re-correr PCD): frustración y densidad del subgrafo inducido por el
      núcleo, frente a 1000 conjuntos estratificados por decil de grado y a
      los |núcleo| actores elegibles de mayor grado.
  (b) Null de p_norm por permutación de signos (1000 perm, partición fija):
      cada nodo contra su distribución nula a SU grado; BH sobre los nodos no
      neutrales. Se reporta la fracción del núcleo organizador significativa
      (q < 0,05) y la de nodos de grado <= 3 con p_norm = 1 (pureza trivial).

Salida: results/analysis_core_validation_temporal.csv
Uso:    set PYTHONIOENCODING=utf-8 && python scripts/analysis_core_validation_temporal.py
"""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

from signed_cleavage.data.mart import load_interactions
from signed_cleavage.core.plane import induced_subgraph_stats
from signed_cleavage.graph.builder import build_snapshots, sparse_adjacency_matrix
from signed_cleavage.metrics.nulls import degree_stratified_sample
from signed_cleavage.metrics.temporal import permute_signs
from signed_cleavage.paths import RESULTS_DIR as RESULTS

SEED, N_NULL, N_PERM, MIN_DEG = 42, 1000, 1000, 5
JUNK = {"0", "nan", ""}


def main() -> None:
    rng = np.random.default_rng(SEED)
    df = load_interactions()
    with contextlib.redirect_stdout(io.StringIO()):
        snaps = build_snapshots(df, window="semester", sign_rule="sum", k_min=3)
    sc = pd.read_csv(RESULTS / "stage2_nucleus" / "H03_node_scores.csv")
    plane = pd.read_csv(RESULTS / "core_plane_temporal.csv")

    rows = []
    for p in sorted(snaps):
        A, nodes = sparse_adjacency_matrix(snaps[p])
        A = A.tocsr()
        idx = {n: i for i, n in enumerate(nodes)}
        s = sc[sc["period"] == p].set_index("actor")
        x = np.array([s.loc[n, "block"] if n in s.index else 0 for n in nodes], float)
        pl = plane[plane["period"] == p]
        core = [a for a in pl.loc[pl["rol_plano"] == "nucleo_organizador", "actor"] if a in idx]
        deg = pd.Series(np.asarray((abs(A) > 0).sum(axis=1)).ravel(), index=nodes)
        elig = [n for n in nodes if x[idx[n]] != 0 and deg[n] >= MIN_DEG and str(n) not in JUNK]
        if len(core) < 3 or len(elig) < 10:
            continue
        pool = deg.loc[elig]

        # (a) benchmark
        c = induced_subgraph_stats(A, [idx[n] for n in core], x)
        top = list(pool.sort_values(ascending=False).index[:len(core)])
        t = induced_subgraph_stats(A, [idx[n] for n in top], x)
        nf, nd = [], []
        for _ in range(N_NULL):
            st = induced_subgraph_stats(A, [idx[n] for n in degree_stratified_sample(pool, core, rng)], x)
            nf.append(st["frust"]); nd.append(st["density"])
        nf, nd = np.array(nf), np.array(nd)

        # (b) null de p_norm por nodo
        dvec = deg.to_numpy().astype(float)
        p_obs = x * (A @ x)
        ge = np.zeros(len(nodes))
        for _ in range(N_PERM):
            Ap = permute_signs(A, rng)
            ge += (x * (Ap @ x)) >= p_obs - 1e-12
        pval = (ge + 1) / (N_PERM + 1)
        nn = np.where(x != 0)[0]
        q = np.full(len(nodes), np.nan)
        q[nn] = false_discovery_control(pval[nn], method="bh")
        core_i = np.array([idx[n] for n in core])
        gvec = np.asarray((abs(A) > 0).astype(float) @ (x != 0).astype(float)).ravel()
        triv = np.where((x != 0) & (dvec <= 3) & (np.abs(p_obs - gvec) < 1e-9) & (gvec > 0))[0]

        rows.append({
            "period": p, "core_n": len(core),
            "frust_core": round(c["frust"], 4), "frust_null": round(float(np.nanmean(nf)), 4),
            "frust_top_degree": round(t["frust"], 4),
            "p_frust": np.nan if np.isnan(c["frust"]) else (np.sum(nf <= c["frust"]) + 1) / (N_NULL + 1),
            "density_core": round(c["density"], 4), "density_null": round(float(np.nanmean(nd)), 4),
            "p_density": (np.sum(nd >= c["density"]) + 1) / (N_NULL + 1),
            "frac_core_sig_q05": round(float(np.mean(q[core_i] < 0.05)), 4),
            "n_trivial_pure_lowdeg": len(triv),
            "frac_trivial_sig_q05": round(float(np.mean(q[triv] < 0.05)), 4) if len(triv) else np.nan,
        })
        r = rows[-1]
        print(f"{p}: núcleo={len(core):2d} frust {r['frust_core']:.2f} vs null {r['frust_null']:.2f} "
              f"(top {r['frust_top_degree']:.2f}, p={r['p_frust']:.3f}) dens p={r['p_density']:.2f} | "
              f"núcleo sig {r['frac_core_sig_q05']:.2f} triviales sig {r['frac_trivial_sig_q05']}")

    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "analysis_core_validation_temporal.csv", index=False)
    print(f"\nperiodos: {len(d)} | frustración núcleo < null (p<0,05) en {(d.p_frust < 0.05).sum()} "
          f"| densidad > null (p<0,05) en {(d.p_density < 0.05).sum()}")
    print(f"frust media núcleo {d.frust_core.mean():.3f} | null {d.frust_null.mean():.3f} | top-grado {d.frust_top_degree.mean():.3f}")
    print(f"fracción del núcleo significativa (q<0,05) media {d.frac_core_sig_q05.mean():.3f}; "
          f"triviales significativos {np.nanmean(d.frac_trivial_sig_q05):.3f}")
    print(f"-> {RESULTS / 'analysis_core_validation_temporal.csv'}")


if __name__ == "__main__":
    main()
