"""
scripts/analysis_dividing_line_persistence.py
=============================================
Persistencia de la línea divisoria L_t (D15) entre semestres consecutivos
(revisión 2026-12-10, PR-04-persistencia-linea) y destino de las negativas de
sus miembros de alto volumen (PR-04-blanco-comun-intrabloque).

La cifra «50 % frente a 36 %» de analysis_dividing_line.csv
(persist_neutral / base_neutral) se calculó sobre TODOS los neutrales. Aquí:

  obs         P(i ∈ L_{t+1} | i ∈ L_t), actores presentes en t y t+1
  base_crude  P(i ∈ L_{t+1} | i ∉ L_t)  (sin condicionar)
  base_g      igual, estandarizada a la distribución de g_i(t) de L_t
              (estratos g = 1-2, 3-5, 6-9, 10+)
  base_deg    igual, estratos de grado (1-2, 3-4, 5-9, 10+)
  base_elig   igual a base_g, pero los comparadores son solo los asignados a
              un bloque con g_i > tau_t (los «elegibles por volumen» que no
              quedaron en la línea)
Prueba de signos unilateral (obs > base) sobre las 24 transiciones.

Blancos comunes intra-bloque: para los miembros de L_t con g >= 6, sus
aristas negativas hacia actores asignados se separan según el bloque de
coalición (results/actor_coalitions.csv) del actor y del blanco: propio,
otro (izq<->der), ctr, sin etiqueta.

Partición: PCD por semestre con los parámetros preregistrados (alpha=1,
beta=0.01, n_restarts=10, max_iter=50, seed=42), igual que
analysis_dividing_line.py.

Salida: results/analysis_dividing_line_persistence.csv (por transición + fila
        "resumen")
        results/analysis_dividing_line_intrabloc.csv (miembros de L_t, g >= 6)
Uso:    python scripts/analysis_dividing_line_persistence.py
"""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pandas as pd

from signed_cleavage.data.mart import load_interactions
from signed_cleavage.detectors.pcd import pcd_blocks
from signed_cleavage.graph.builder import build_snapshots, sparse_adjacency_matrix
from signed_cleavage.metrics.dividing_line import (DEG_BINS, G_BINS, formal_line,
                                         line_transition, negative_ties_by_bloc,
                                         node_table, sign_test_greater)
from signed_cleavage.paths import RESULTS_DIR as RESULTS

SEED = 42
PCD_KW = dict(alpha=1.0, beta=0.01, n_restarts=10, max_iter=50, seed=SEED)
G_HIGH = 6


def partitions(df: pd.DataFrame):
    with contextlib.redirect_stdout(io.StringIO()):
        snaps = build_snapshots(df, window="semester", sign_rule="sum", k_min=3)
    for period in sorted(snaps):
        A, nodes = sparse_adjacency_matrix(snaps[period])
        A = A.tocsr()
        yield period, A, nodes, pcd_blocks(A, nodes, **PCD_KW)


def main() -> None:
    df = load_interactions()
    lab = pd.read_csv(RESULTS / "actor_coalitions.csv")
    labels = dict(zip(lab.actor, lab.bloque))

    tables, intra = [], []
    for period, A, nodes, x in partitions(df):
        tables.append(node_table(A, nodes, x, period, beta=PCD_KW["beta"]))
        _, rows = formal_line(A, nodes, x, period, beta=PCD_KW["beta"])
        idx = {n: k for k, n in enumerate(nodes)}
        for r in rows:
            if r["g"] >= G_HIGH:
                intra.append({**{k: r[k] for k in ("period", "actor", "deg", "g", "tipo")},
                              "bloque": labels.get(r["actor"], ""),
                              **negative_ties_by_bloc(A, nodes, x, idx[r["actor"]], labels)})

    # chequeo: la L_t recalculada es la de analysis_dividing_line_formal.csv
    ref = pd.read_csv(RESULTS / "analysis_dividing_line_formal.csv")
    mine = pd.concat(tables)
    mine = mine[mine.in_line]
    same = set(zip(ref.period, ref.actor)) == set(zip(mine.period, mine.actor))
    print(f"L_t coincide con analysis_dividing_line_formal.csv: {same} "
          f"({len(mine)} vs {len(ref)} actor-semestres)")

    rows = []
    for prev, nxt in zip(tables[:-1], tables[1:]):
        r = {"period": prev.period.iloc[0], "period_next": nxt.period.iloc[0]}
        tg = line_transition(prev, nxt, by="g", bins=G_BINS)
        r.update({"n_common": tg["n_common"], "n_line_t": tg["n_line_t"],
                  "n_dropped_g": tg["n_dropped"], "obs": tg["obs"],
                  "base_crude": tg["base_crude"], "base_g": tg["base_strat"]})
        td = line_transition(prev, nxt, by="deg", bins=DEG_BINS)
        r.update({"obs_deg": td["obs"], "base_deg": td["base_strat"],
                  "n_dropped_deg": td["n_dropped"]})
        te = line_transition(prev, nxt, by="g", bins=G_BINS, eligible_only=True)
        r.update({"obs_elig": te["obs"], "base_elig": te["base_strat"],
                  "n_comparators_elig": te["n_comparators"], "n_dropped_elig": te["n_dropped"]})
        rows.append(r)
    out = pd.DataFrame(rows)

    summ = {"period": "resumen"}
    for col, ocol in [("base_crude", "obs"), ("base_g", "obs"),
                      ("base_deg", "obs_deg"), ("base_elig", "obs_elig")]:
        st = sign_test_greater(out[ocol], out[col])
        summ.update({f"{ocol}_mean_vs_{col}": out[ocol].mean(), f"{col}": out[col].mean(),
                     f"signtest_{col}_npos": st["n_pos"], f"signtest_{col}_n": st["n"],
                     f"signtest_{col}_p": st["p"]})
        print(f"obs {out[ocol].mean():.3f} vs {col} {out[col].mean():.3f}: "
              f"{st['n_pos']}/{st['n']} transiciones obs>base, p={st['p']:.2g}")
    pooled = (out.obs * (out.n_line_t - out.n_dropped_g)).sum() / (out.n_line_t - out.n_dropped_g).sum()
    print(f"obs agrupado (ponderado por n): {pooled:.3f}")
    out = pd.concat([out, pd.DataFrame([summ])], ignore_index=True)
    out.to_csv(RESULTS / "analysis_dividing_line_persistence.csv", index=False)

    # ---- blancos comunes: negativas al propio bloque vs al otro ----------- #
    I = pd.DataFrame(intra)
    I.to_csv(RESULTS / "analysis_dividing_line_intrabloc.csv", index=False)
    lab_I = I[I.bloque.isin(["izq", "der", "ctr"])]
    print(f"\nL_t con g>={G_HIGH}: {len(I)} actor-semestres; con etiqueta: {len(lab_I)}")
    for name, sub in [("todos etiquetados", lab_I),
                      ("blancos comunes", lab_I[lab_I.tipo == "blanco_comun"])]:
        for b in ["izq", "der", "ctr"]:
            s = sub[sub.bloque == b]
            tot = s[["neg_own", "neg_other", "neg_ctr", "neg_unlabeled"]].sum()
            if tot.sum():
                print(f"  {name:18s} {b}: n={len(s):3d}  neg propio/otro/ctr/sin = "
                      + "/".join(f"{v / tot.sum():.2f}" for v in tot)
                      + f"  (aristas {int(tot.sum())})")
    top = I.sort_values("g", ascending=False).head(15)
    print(top[["period", "actor", "bloque", "g", "tipo", "neg_assigned", "neg_own",
               "neg_other", "neg_ctr", "neg_unlabeled", "neg_to_izq", "neg_to_der"]].to_string(index=False))


if __name__ == "__main__":
    main()
