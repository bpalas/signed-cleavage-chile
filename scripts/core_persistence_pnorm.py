"""
scripts/core_persistence_pnorm.py
=================================
Persistencia temporal del NUCLEO ORGANIZADOR definido en el plano
(grado, pureza p_norm) — la taxonomia de 4 roles de core_plane.py — aplicada
a los 25 snapshots semestrales.

Motivo (peer review 2026-11-22, critico C1): la Fig. 2 original contaba
pertenencia al "nucleo_polarizante" de H03_node_scores.csv, definido por el
percentil 80 de p(i) CRUDO, que la propia tesis descarta por estar dominado
por el grado (r = 0,96). Este script recalcula la persistencia con la
definicion que la tesis defiende (Cap. 5, ec. corescore y tabla de roles):

    nodos no neutrales con deg >= 5; umbrales en la mediana de grado y de p_norm
    alto grado + alta pureza  -> nucleo_organizador
    alto grado + baja pureza  -> disputado (objeto central)
    bajo grado + alta pureza  -> periferia_leal
    bajo grado + baja pureza  -> marginal

Entradas: data/mart/signed_network.parquet, results/stage2_nucleus/H03_node_scores.csv
Salidas : results/core_plane_temporal.csv   (periodo x actor x rol)
          results/core_persistence_pnorm.csv (actor x n_periodos por rol)

Uso: python scripts/core_persistence_pnorm.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from signed_cleavage.data.mart import load_interactions
from signed_cleavage.core.plane import plane_roles
from signed_cleavage.graph.builder import build_snapshots, sparse_adjacency_matrix
from signed_cleavage.paths import RESULTS_DIR as RESULTS

SCORES = RESULTS / "stage2_nucleus" / "H03_node_scores.csv"
MIN_DEG = 5
# WHY: el actor basura "0"/"nan" (artefacto de parseo) participó en PCD; se
# conserva en x (fiel a la partición) pero no es elegible ni entra en medianas.
JUNK = {"0", "nan", ""}


def classify_period(G, sp: pd.DataFrame, period: str) -> pd.DataFrame:
    A_s, nodes = sparse_adjacency_matrix(G)
    blocks = np.array([sp.loc[n, "block"] if n in sp.index else 0 for n in nodes])
    d = plane_roles(A_s, nodes, blocks, MIN_DEG, exclude=JUNK)
    if d.empty:
        return d
    d.insert(0, "period", period)
    return d[["period", "actor", "degree", "p_obs", "block",
              "p_norm", "core_score", "rol_plano"]]


def main():
    df = load_interactions()
    snaps = build_snapshots(df, window="semester", sign_rule="sum", k_min=3)
    scores = pd.read_csv(SCORES)

    parts = []
    for period in sorted(snaps):
        sp = scores[scores["period"] == period].set_index("actor")
        d = classify_period(snaps[period], sp, period)
        if not d.empty:
            parts.append(d)
    plane = pd.concat(parts, ignore_index=True)
    plane.to_csv(RESULTS / "core_plane_temporal.csv", index=False)

    pers = (plane.pivot_table(index="actor", columns="rol_plano", values="period",
                              aggfunc="nunique", fill_value=0)
                 .reindex(columns=["nucleo_organizador", "disputado",
                                   "periferia_leal", "marginal"], fill_value=0))
    pers["n_periodos_clasificado"] = pers.sum(axis=1)
    pers = pers.sort_values(["nucleo_organizador", "n_periodos_clasificado"],
                            ascending=False)
    pers.to_csv(RESULTS / "core_persistence_pnorm.csv")

    n_periods = plane["period"].nunique()
    print(f"Periodos clasificados: {n_periods}")
    print("\nTop-20 por periodos en NUCLEO ORGANIZADOR (p_norm):")
    print(pers.head(20).to_string())
    print(f"\nActores en nucleo organizador >= 10 periodos: "
          f"{(pers['nucleo_organizador'] >= 10).sum()}")
    for name in ["gabriel boric", "sebastián piñera", "camila vallejo",
                 "josé antonio kast", "michelle bachelet", "yasna provoste"]:
        if name in pers.index:
            print(f"  {name}: {pers.loc[name].to_dict()}")


if __name__ == "__main__":
    main()
