"""
scripts/analysis_core_procedure_null.py
=======================================
Null de PROCEDIMIENTO COMPLETO para la coherencia del núcleo organizador
(plan de defensa, punto 3: circularidad de la Tab. 6.1).

El benchmark por grado compara el núcleo con conjuntos de igual grado, pero el
núcleo se elige por pureza alta, de modo que parte de su baja frustración se
sigue de la definición. Para separar lo que aporta la selección de lo que
aportan los datos, aquí se aplica TODO el procedimiento a redes nulas:

    permutar signos (misma topología y misma fracción de negativas)
      -> PCD (mismos parámetros) -> plano (grado, p_norm) -> núcleo
      -> frustración del subgrafo inducido respecto de la partición nula

Si el núcleo observado es menos frustrado que el núcleo que el mismo
procedimiento extrae de redes sin estructura de signos, la coherencia no es un
artefacto de la selección por pureza.

Por periodo se reportan: tamaño y frustración del núcleo observado, media y
cuantiles de la frustración del núcleo nulo, y p unilateral
(#{null <= obs} + 1) / (N + 1).

Salida: results/analysis_core_procedure_null.csv (resumen por periodo)
        results/analysis_core_procedure_null_draws.csv (réplicas)
Uso:    python scripts/analysis_core_procedure_null.py [N_NULL] [N_WORKERS]
"""

from __future__ import annotations

import contextlib
import io
import sys

import numpy as np
import pandas as pd

from signed_cleavage.data.mart import load_interactions
from signed_cleavage.core.plane import induced_subgraph_stats, plane_roles
from signed_cleavage.detectors.pcd import run_pcd
from signed_cleavage.graph.builder import build_snapshots, sparse_adjacency_matrix
from signed_cleavage.metrics.temporal import permute_signs
from signed_cleavage.parallel import run_tasks
from signed_cleavage.paths import RESULTS_DIR as RESULTS

SEED, MIN_DEG = 42, 5
JUNK = {"0", "nan", ""}
PCD_KW = dict(alpha=1.0, beta=0.01, n_restarts=10, max_iter=50, seed=SEED)

_SNAPS: dict = {}


def _init() -> None:
    df = load_interactions()
    with contextlib.redirect_stdout(io.StringIO()):
        snaps = build_snapshots(df, window="semester", sign_rule="sum", k_min=3)
    for p, G in snaps.items():
        if G.number_of_nodes() >= 5:
            A, nodes = sparse_adjacency_matrix(G)
            _SNAPS[p] = (A.tocsr(), nodes)


def core_frustration(A, nodes) -> dict:
    """Procedimiento completo de la tesis sobre A: PCD -> plano -> núcleo."""
    with contextlib.redirect_stdout(io.StringIO()):
        x = np.asarray(run_pcd(A, nodes, **PCD_KW).x, dtype=int)
    d = plane_roles(A, nodes, x, MIN_DEG, exclude=JUNK)
    core = d.loc[d["rol_plano"] == "nucleo_organizador", "actor"]
    idx = {n: i for i, n in enumerate(nodes)}
    ii = [idx[a] for a in core]
    if len(ii) < 2:
        return {"core_n": len(ii), "core_m": 0, "core_frust": np.nan}
    st = induced_subgraph_stats(A, ii, x)
    return {"core_n": st["n"], "core_m": st["m"], "core_frust": st["frust"]}


def task(t: tuple) -> dict:
    period, rep = t
    if not _SNAPS:
        _init()
    A, nodes = _SNAPS[period]
    if rep < 0:                       # observado
        return {"period": period, "rep": rep, **core_frustration(A, nodes)}
    rng = np.random.default_rng([SEED, rep, int(period[:4]), int(period[-1])])
    return {"period": period, "rep": rep,
            **core_frustration(permute_signs(A, rng), nodes)}


def main() -> None:
    n_null = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    n_workers = int(sys.argv[2]) if len(sys.argv) > 2 else None
    _init()
    periods = sorted(_SNAPS)
    tasks = [(p, r) for p in periods for r in range(-1, n_null)]
    draws_path = RESULTS / "analysis_core_procedure_null_draws.csv"
    d = run_tasks(task, tasks, draws_path, n_workers=n_workers, initializer=_init,
                  resume=False)

    rows = []
    for p in periods:
        g = d[d["period"] == p]
        obs = g[g["rep"] == -1].iloc[0]
        nul = g.loc[g["rep"] >= 0, "core_frust"].dropna().to_numpy()
        nn = g.loc[g["rep"] >= 0, "core_n"].to_numpy()
        rows.append({
            "period": p,
            "core_n_obs": int(obs["core_n"]),
            "core_n_null_mean": float(np.mean(nn)),
            "frust_obs": float(obs["core_frust"]),
            "frust_null_mean": float(np.mean(nul)) if len(nul) else np.nan,
            "frust_null_q05": float(np.quantile(nul, 0.05)) if len(nul) else np.nan,
            "frust_null_q95": float(np.quantile(nul, 0.95)) if len(nul) else np.nan,
            "n_null": len(nul),
            "p": (np.sum(nul <= obs["core_frust"]) + 1) / (len(nul) + 1)
                 if len(nul) and not np.isnan(obs["core_frust"]) else np.nan,
        })
    out = pd.DataFrame(rows)
    path = RESULTS / "analysis_core_procedure_null.csv"
    out.to_csv(path, index=False)
    print(out.round(3).to_string(index=False))
    print(f"\nnúcleo observado menos frustrado que el núcleo nulo (p<0,05) en "
          f"{(out.p < 0.05).sum()}/{len(out)} periodos | frust media obs "
          f"{out.frust_obs.mean():.3f} vs núcleo nulo {out.frust_null_mean.mean():.3f}")
    print(f"-> {path}")


if __name__ == "__main__":
    main()
