"""
scripts/analysis_entity_ambiguity.py
====================================
Entidades ambiguas y nodos-rol (revisión 2026-12-10, PR-05-entidades).

1. Tabla de los 400 nombres más mencionados (results/analysis_entity_ambiguity.csv):
   tipo de nodo (rol / colectivo de gobierno / nombre, según los sets
   explícitos de abajo), variantes largas coexistentes en el corpus
   («ricardo lagos» -> «ricardo lagos weber», «ricardo lagos escobar», ...)
   con sus menciones y años, y una marca de ambigüedad. NO fusiona nombres.

2. Sensibilidad (en memoria; no sobreescribe ningún CSV existente): se
   descartan las interacciones que tocan a los nodos-rol, se reconstruyen los
   snapshots y se re-corre PCD (parámetros preregistrados). Se comparan con la
   red completa:
     (a) la Tabla de la línea divisoria: fracción de tipos de L_t en toda la
         línea, g >= 6 y g >= 10;
     (b) la persistencia de roles p_norm (nº de semestres en cada cuadrante)
         de Boric, Piñera y Kast.
   Variante «rol»: excluye ROLE_NODES. Variante «rol+colectivo»: excluye
   también COLLECTIVE_GOV_NODES (que la tesis conserva como actores colectivos).
   El resultado se imprime y se agrega como filas al final del CSV, con
   tipo_nodo = "_sensibilidad".

Salida: results/analysis_entity_ambiguity.csv
Uso:    python scripts/analysis_entity_ambiguity.py
"""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pandas as pd

from signed_cleavage.data.mart import load_interactions
from signed_cleavage.core.plane import plane_roles
from signed_cleavage.data.entities import ambiguity_table
from signed_cleavage.detectors.pcd import pcd_blocks
from signed_cleavage.graph.builder import build_snapshots, sparse_adjacency_matrix
from signed_cleavage.metrics.dividing_line import JUNK, formal_line
from signed_cleavage.paths import RESULTS_DIR as RESULTS

TOP = 400
PCD_KW = dict(alpha=1.0, beta=0.01, n_restarts=10, max_iter=50, seed=42)

# Cargos o marcadores sin persona identificable, tal como aparecen en el corpus
# (búsqueda de «presidente», «ministro», «indefinido», etc. en el corpus).
ROLE_NODES = {
    "presidente", "presidenta", "presidente de la república", "presidenta de la república",
    "indefinido", "ministro de hacienda", "ministro del interior", "ministra del interior",
    "ministro de justicia", "ministro de energía", "ministra de salud", "fiscal nacional",
    "jefe de gabinete", "presidente del banco central", "directora nacional del trabajo",
}
# Actores colectivos de gobierno/oposición (la tesis los conserva).
COLLECTIVE_GOV_NODES = {
    "gobierno", "el gobierno", "gobierno de chile", "gobierno actual", "ejecutivo",
    "oposición", "la oposición", "oficialismo",
}
# Homónimos señalados en la revisión (personas distintas, no alias).
KNOWN_HOMONYMS = {
    "ricardo lagos": "Lagos Escobar (expresidente) o Lagos Weber (senador)",
    "hernán larraín": "Larraín Fernández (senador UDI, ministro) o Larraín Matte (Evópoli)",
}
FOCUS = ["gabriel boric", "sebastián piñera", "josé antonio kast"]
TYPES = ["blanco_comun", "cruzado_equilibrado", "puente", "un_bloque"]


def run_variant(df: pd.DataFrame, excluded: set) -> tuple[dict, pd.DataFrame]:
    d = df[~df.actor_1.isin(excluded) & ~df.actor_2.isin(excluded)]
    with contextlib.redirect_stdout(io.StringIO()):
        snaps = build_snapshots(d, window="semester", sign_rule="sum", k_min=3)
    line, plane = [], []
    for period in sorted(snaps):
        A, nodes = sparse_adjacency_matrix(snaps[period])
        A = A.tocsr()
        x = pcd_blocks(A, nodes, **PCD_KW)
        line += formal_line(A, nodes, x, period, beta=PCD_KW["beta"])[1]
        p = plane_roles(A, nodes, x, min_deg=5, exclude=JUNK)
        plane.append(p.assign(period=period))
    L = pd.DataFrame(line)
    tab = {}
    for lab, sub in [("toda", L), ("g6", L[L.g >= 6]), ("g10", L[L.g >= 10])]:
        tab[f"n_{lab}"] = len(sub)
        fr = sub.tipo.value_counts(normalize=True)
        for t in TYPES:
            tab[f"{t}_{lab}"] = float(fr.get(t, 0.0))
    P = pd.concat(plane)
    roles = (P[P.actor.isin(FOCUS)].pivot_table(index="actor", columns="rol_plano",
                                                 values="period", aggfunc="nunique",
                                                 fill_value=0))
    return tab, roles


def main() -> None:
    df = load_interactions()
    tab = ambiguity_table(df, top=TOP, roles=ROLE_NODES, collective=COLLECTIVE_GOV_NODES,
                          known_homonyms=KNOWN_HOMONYMS)
    present = sorted(ROLE_NODES & set(pd.concat([df.actor_1, df.actor_2])))
    print(f"Nodos-rol presentes en el corpus: {len(present)}/{len(ROLE_NODES)}; en el top-{TOP}: "
          f"{tab[tab.tipo_nodo == 'rol'].actor.tolist()}")
    print(f"Colectivos de gobierno en el top-{TOP}: "
          f"{tab[tab.tipo_nodo == 'colectivo_gobierno'].actor.tolist()}")
    amb = tab[tab.ambiguedad != ""]
    print(f"\nNombres del top-{TOP} con variantes largas: {len(amb)}")
    print(amb[["actor", "mentions", "ambiguedad", "variantes_largas"]].to_string(index=False))

    sens, roles_out = [], {}
    for name, excl in [("completa", set()), ("sin_rol", ROLE_NODES),
                       ("sin_rol_ni_colectivo", ROLE_NODES | COLLECTIVE_GOV_NODES)]:
        t, r = run_variant(df, excl)
        sens.append({"variante": name, **t})
        roles_out[name] = r
    S = pd.DataFrame(sens).set_index("variante")
    print("\nLínea divisoria (fracciones por tipo):")
    print(S.round(3).T.to_string())
    print("\nRoles p_norm (nº de semestres por cuadrante):")
    for name, r in roles_out.items():
        print(f"-- {name}\n{r.to_string()}")

    # chequeo: la variante completa reproduce las salidas versionadas
    ref = pd.read_csv(RESULTS / "core_persistence_pnorm.csv").set_index("actor")
    base = roles_out["completa"]
    ok = all(int(base.loc[a].get(c, 0)) == int(ref.loc[a, c]) for a in FOCUS for c in base.columns)
    print(f"\nvariante completa = core_persistence_pnorm.csv: {ok}")

    extra = []
    for name, row in S.iterrows():
        rec = {"actor": f"_linea_{name}", "tipo_nodo": "_sensibilidad",
               "variantes_largas": "; ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                                             for k, v in row.items())}
        extra.append(rec)
    for name, r in roles_out.items():
        for a in r.index:
            extra.append({"actor": f"_roles_{name}_{a}", "tipo_nodo": "_sensibilidad",
                          "variantes_largas": "; ".join(f"{c}={int(v)}" for c, v in r.loc[a].items())})
    out = pd.concat([tab, pd.DataFrame(extra)], ignore_index=True)
    out.to_csv(RESULTS / "analysis_entity_ambiguity.csv", index=False)


if __name__ == "__main__":
    main()
