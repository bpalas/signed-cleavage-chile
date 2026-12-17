"""
scripts/analysis_axis_localization.py
=====================================
Eje vs centralidad y localización de v_1 (revisión 2026-12-10, PR-04).

Por semestre (25 snapshots):
  n_nodes            actores del snapshot
  corr_signed        |corr(u, u_|A|)|: eje signado vs centralidad (reproduce
                     corr_axis_centrality_t de analysis_stability_null.csv)
  corr_abs           |corr(|u|, u_|A|)|: magnitud del eje vs centralidad
  ipr, n_eff         IPR de v_1 y su inverso (nodos efectivos)
  n50                mínimo de actores que concentran > 50 % de ||v_1||^2
  n_lcc              actores de la mayor componente conexa
  ipr_norm, n_eff_norm, n50_norm  lo mismo para el eigenvector de
                     D^{-1/2} A D^{-1/2} (|A| en D), calculado en la mayor
                     componente (ver signed_cleavage.metrics.axis_diagnostics.normalized_axis)
  corr_side_norm     |corr(u, u_norm)| dentro del periodo, en la mayor componente
Por transición (fila del periodo de origen; NaN en el último):
  side_v1            acuerdo de bloque con v_1 (= side_obs de la tesis)
  side_norm          acuerdo de bloque con el eigenvector normalizado (control;
                     misma definición: signed_cleavage.metrics.temporal.side_agreement)
  r_norm             |corr| entre ejes normalizados consecutivos

Salida: results/analysis_axis_localization.csv
Uso:    set PYTHONIOENCODING=utf-8 && python scripts/analysis_axis_localization.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from signed_cleavage.data.mart import load_interactions
from signed_cleavage.metrics.axis_diagnostics import (abs_pearson, ipr, n_for_mass,
                                            normalized_axis, semester_matrices)
from signed_cleavage.metrics.temporal import _principal_eigvec, eigvec_abs_corr, side_agreement
from signed_cleavage.paths import RESULTS_DIR as RESULTS


def main() -> None:
    df = load_interactions()
    P, mats = semester_matrices(df)
    U = {p: _principal_eigvec(mats[p][0]) for p in P}
    Uabs = {p: _principal_eigvec(abs(mats[p][0]).astype(float)) for p in P}
    Un = {}
    for p in P:
        un, mask = normalized_axis(mats[p][0])           # sobre la mayor componente
        Un[p] = (un, [n for n, k in zip(mats[p][1], mask) if k], mask)

    rows = []
    for i, p in enumerate(P):
        u, ua, nodes = U[p], Uabs[p], mats[p][1]
        un, nodes_n, mask = Un[p]
        row = {"period": p, "n_nodes": len(nodes), "n_lcc": int(mask.sum()),
               "corr_signed": abs_pearson(u, ua), "corr_abs": abs_pearson(np.abs(u), ua),
               "ipr": ipr(u), "n_eff": 1 / ipr(u), "n50": n_for_mass(u),
               "ipr_norm": ipr(un), "n_eff_norm": 1 / ipr(un), "n50_norm": n_for_mass(un),
               "corr_side_norm": abs_pearson(u[mask], un),
               "period_next": None, "side_v1": np.nan, "side_norm": np.nan, "r_norm": np.nan}
        if i + 1 < len(P):
            q = P[i + 1]
            row.update(period_next=q,
                       side_v1=side_agreement(u, nodes, U[q], mats[q][1]),
                       side_norm=side_agreement(un, nodes_n, Un[q][0], Un[q][1]),
                       r_norm=eigvec_abs_corr(un, nodes_n, Un[q][0], Un[q][1]))
        rows.append(row)
    d = pd.DataFrame(rows).round(4)
    out = RESULTS / "analysis_axis_localization.csv"
    d.to_csv(out, index=False)

    print(d[["period", "n_nodes", "n_lcc", "corr_signed", "corr_abs", "n_eff", "n50",
             "n_eff_norm", "n50_norm", "side_v1", "side_norm"]].to_string(index=False))
    tr = d.dropna(subset=["side_v1"])
    print(f"\n|corr(u, u_|A|)| media 24 periodos de origen: {tr.corr_signed.mean():.3f} "
          f"(25 periodos: {d.corr_signed.mean():.3f})")
    print(f"|corr(|u|, u_|A|)| media {d.corr_abs.mean():.3f} [{d.corr_abs.min():.3f}, {d.corr_abs.max():.3f}]")
    print(f"nodos efectivos 1/IPR: mediana {d.n_eff.median():.1f} [{d.n_eff.min():.1f}, {d.n_eff.max():.1f}]; "
          f"n50 mediana {d.n50.median():.0f} [{d.n50.min()}, {d.n50.max()}]; "
          f"n50/n mediana {(d.n50 / d.n_nodes).median():.3f}")
    print(f"normalizado: 1/IPR mediana {d.n_eff_norm.median():.1f} [{d.n_eff_norm.min():.1f}, {d.n_eff_norm.max():.1f}]; "
          f"n50 mediana {d.n50_norm.median():.0f} [{d.n50_norm.min()}, {d.n50_norm.max()}]")
    print(f"acuerdo de bloque v_1 media {tr.side_v1.mean():.3f} (mín {tr.side_v1.min():.3f}) | "
          f"normalizado media {tr.side_norm.mean():.3f} (mín {tr.side_norm.min():.3f}, "
          f"en {tr.loc[tr.side_norm.idxmin(), 'period']}) | r_norm media {tr.r_norm.mean():.3f}")
    print(f"|corr(u, u_norm)| media {d.corr_side_norm.mean():.3f}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
