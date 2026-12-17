"""
scripts/analysis_cl1_bipartition_null.py
========================================
Test de la cláusula Cl1 (eje antagónico) sobre la bipartición GLOBAL.

Cl1 exige que la red se organice en dos bloques cohesivos y antagónicos. Hasta
ahora se apoyaba en la coherencia del núcleo organizador; aquí se contrasta la
bipartición completa de PCD contra el mismo procedimiento aplicado a redes con
los signos permutados (misma topología y misma fracción de aristas negativas):

    POL_e   fracción neta de aristas no neutrales que respetan la bipartición
    CC_pos  fracción de aristas intra-bloque que son positivas (cohesión)
    CC_neg  fracción de aristas inter-bloque que son negativas (antagonismo)

Con signos permutados PCD también encuentra alguna bipartición (optimiza sobre
cualquier red), así que el null mide cuánta organización produce el algoritmo
por sí solo. p unilateral: (#{null >= obs} + 1) / (N + 1).

Salida: results/analysis_cl1_bipartition_null.csv
Uso:    python scripts/analysis_cl1_bipartition_null.py [N_NULL] [N_WORKERS]
"""

from __future__ import annotations

import contextlib
import io
import sys

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

from signed_cleavage.data.mart import load_interactions
from signed_cleavage.detectors.pcd import run_pcd
from signed_cleavage.graph.builder import build_snapshots, sparse_adjacency_matrix
from signed_cleavage.metrics.temporal import permute_signs
from signed_cleavage.parallel import run_tasks
from signed_cleavage.paths import RESULTS_DIR as RESULTS

SEED = 42
PCD_KW = dict(alpha=1.0, beta=0.01, n_restarts=10, max_iter=50, seed=SEED)
_SNAPS: dict = {}


def _init() -> None:
    df = load_interactions()
    with contextlib.redirect_stdout(io.StringIO()):
        snaps = build_snapshots(df, window="semester", sign_rule="sum", k_min=3)
    for p, G in snaps.items():
        A, nodes = sparse_adjacency_matrix(G)
        _SNAPS[p] = (A.tocsr(), nodes)


def bipartition_stats(A, nodes) -> dict:
    with contextlib.redirect_stdout(io.StringIO()):
        x = np.asarray(run_pcd(A, nodes, **PCD_KW).x, dtype=float)
    C = A.tocoo()
    m = (C.row < C.col) & (x[C.row] != 0) & (x[C.col] != 0)
    s, same = C.data[m], x[C.row[m]] == x[C.col[m]]
    return {"POL_e": float(np.mean(np.where(same, s > 0, s < 0)) * 2 - 1) if m.any() else np.nan,
            "CC_pos": float(np.mean(s[same] > 0)) if same.any() else np.nan,
            "CC_neg": float(np.mean(s[~same] < 0)) if (~same).any() else np.nan,
            "n_neutral": int(np.sum(x == 0))}


def task(t: tuple) -> dict:
    period, rep = t
    if not _SNAPS:
        _init()
    A, nodes = _SNAPS[period]
    if rep < 0:
        return {"period": period, "rep": rep, **bipartition_stats(A, nodes)}
    rng = np.random.default_rng([SEED, rep, int(period[:4]), int(period[-1])])
    return {"period": period, "rep": rep, **bipartition_stats(permute_signs(A, rng), nodes)}


def main() -> None:
    n_null = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    n_workers = int(sys.argv[2]) if len(sys.argv) > 2 else None
    _init()
    periods = sorted(_SNAPS)
    path_draws = RESULTS / "analysis_cl1_bipartition_null_draws.csv"
    d = run_tasks(task, [(p, r) for p in periods for r in range(-1, n_null)],
                  path_draws, n_workers=n_workers, initializer=_init, resume=False)
    rows = []
    for p in periods:
        g = d[d["period"] == p]
        obs, nul = g[g.rep == -1].iloc[0], g[g.rep >= 0]
        row = {"period": p}
        for k in ["POL_e", "CC_pos", "CC_neg"]:
            v = nul[k].dropna().to_numpy()
            row[f"{k}_obs"] = obs[k]
            ok = len(v) > 0 and not np.isnan(obs[k])
            row[f"{k}_null"] = float(v.mean()) if len(v) else np.nan
            row[f"{k}_null_q95"] = float(np.quantile(v, 0.95)) if len(v) else np.nan
            row[f"{k}_p"] = (np.sum(v >= obs[k]) + 1) / (len(v) + 1) if ok else np.nan
        rows.append(row)
    out = add_bh_q(pd.DataFrame(rows))
    out.to_csv(RESULTS / "analysis_cl1_bipartition_null.csv", index=False)
    print(out.round(3).to_string(index=False))
    for k in ["POL_e", "CC_pos", "CC_neg"]:
        print(f"{k}: obs {out[f'{k}_obs'].mean():.3f} vs null {out[f'{k}_null'].mean():.3f}; "
              f"p<0,05 en {(out[f'{k}_p'] < 0.05).sum()}/{len(out)}; "
              f"q_BH<0,05 en {(out[f'{k}_q'] < 0.05).sum()}/{len(out)}")


def add_bh_q(out: pd.DataFrame) -> pd.DataFrame:
    """q de Benjamini–Hochberg sobre los periodos, por medida (como el recableado de Cl1)."""
    for k in ["POL_e", "CC_pos", "CC_neg"]:
        out[f"{k}_q"] = np.nan
        ok = out[f"{k}_p"].notna()
        if ok.any():
            out.loc[ok, f"{k}_q"] = false_discovery_control(out.loc[ok, f"{k}_p"], method="bh")
    return out


if __name__ == "__main__":
    main()
