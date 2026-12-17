"""
scripts/analysis_pnorm_denominator.py
=====================================
Sensibilidad de la taxonomía del plano (Cap. 5, tabla de roles) al denominador
de la pureza de alineación:

    p_norm_deg(i) = p(i) / deg(i)   grado total (definición vigente, D4)
    p_norm_g(i)   = p(i) / g(i)     aristas hacia nodos no neutrales

Misma partición (H03_node_scores.csv), mismos umbrales (mediana de grado y de
pureza entre nodos con x_i != 0 y deg >= 5). Reproduce core_plane_temporal.csv
con p_norm_deg.

Salida: results/analysis_pnorm_denominator.csv (periodo x actor, ambos roles)
Uso: python scripts/analysis_pnorm_denominator.py
"""
import numpy as np
import pandas as pd

from signed_cleavage.data.mart import load_interactions
from signed_cleavage.graph.builder import build_snapshots, sparse_adjacency_matrix
from signed_cleavage.paths import RESULTS_DIR as RESULTS

MIN_DEG = 5
JUNK = {"0", "nan", ""}
ACTORS = ["gabriel boric", "sebastián piñera", "camila vallejo",
          "josé antonio kast", "michelle bachelet", "yasna provoste",
          "sebastián sichel"]


def roles(A, nodes, x):
    x = np.asarray(x, dtype=float)
    Ax = np.asarray(A @ x).ravel()
    p = x * Ax
    nz = (abs(A) > 0)
    deg = np.asarray(nz.sum(axis=1)).ravel()
    g = np.asarray(nz @ (x != 0).astype(float)).ravel()  # aristas a no neutrales
    names = np.asarray(nodes, dtype=object).astype(str)
    mask = (x != 0) & (deg >= MIN_DEG) & ~np.isin(names, list(JUNK))
    d = pd.DataFrame({"actor": names[mask], "deg": deg[mask], "g": g[mask],
                      "p": p[mask]})
    d["pn_deg"] = d.p / d.deg
    d["pn_g"] = d.p / d.g.where(d.g > 0)
    hi_deg = d.deg >= d.deg.median()
    for k in ("deg", "g"):
        hi = d[f"pn_{k}"] >= d[f"pn_{k}"].median()
        d[f"rol_{k}"] = np.select([hi_deg & hi, hi_deg & ~hi, ~hi_deg & hi],
                                  ["organizador", "objeto", "periferia"],
                                  default="marginal")
    return d


def main():
    df = load_interactions()
    snaps = build_snapshots(df, window="semester", sign_rule="sum", k_min=3)
    scores = pd.read_csv(RESULTS / "stage2_nucleus" / "H03_node_scores.csv")
    parts = []
    for period in sorted(snaps):
        sp = scores[scores["period"] == period].set_index("actor")
        A, nodes = sparse_adjacency_matrix(snaps[period])
        x = np.array([sp.loc[n, "block"] if n in sp.index else 0 for n in nodes])
        d = roles(A, nodes, x)
        d.insert(0, "period", period)
        parts.append(d)
    t = pd.concat(parts, ignore_index=True)
    t.to_csv(RESULTS / "analysis_pnorm_denominator.csv", index=False)

    agree = (t.rol_deg == t.rol_g).mean()
    org_d = t.rol_deg == "organizador"
    org_g = t.rol_g == "organizador"
    jac = (org_d & org_g).sum() / (org_d | org_g).sum()
    print(f"filas actor-periodo: {len(t)}; periodos: {t.period.nunique()}")
    print(f"acuerdo de rol (4 clases): {agree:.3f}")
    print(f"Jaccard del conjunto 'organizador' (todas las filas): {jac:.3f}")
    print(f"corr(pn_deg, pn_g): {t.pn_deg.corr(t.pn_g):.3f}")
    print(f"mediana g/deg: {(t.g / t.deg).median():.3f}")
    print("\nMatriz de transición de roles (filas = deg, columnas = g):")
    print(pd.crosstab(t.rol_deg, t.rol_g).to_string())
    for a in ACTORS:
        s = t[t.actor == a]
        if s.empty:
            continue
        print(f"\n== {a}")
        print(s[["period", "deg", "g", "pn_deg", "rol_deg", "pn_g", "rol_g"]]
              .round(2).to_string(index=False))
    # resumen por actor: periodos como organizador / objeto bajo cada definición
    summ = []
    for a in ACTORS:
        s = t[t.actor == a]
        if s.empty:
            continue
        summ.append({"actor": a, "n": len(s),
                     "org_deg": (s.rol_deg == "organizador").sum(),
                     "obj_deg": (s.rol_deg == "objeto").sum(),
                     "org_g": (s.rol_g == "organizador").sum(),
                     "obj_g": (s.rol_g == "objeto").sum()})
    print("\nResumen:")
    print(pd.DataFrame(summ).to_string(index=False))


if __name__ == "__main__":
    main()
