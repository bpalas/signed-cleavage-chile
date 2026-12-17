"""
scripts/analysis_stability_null.py
==================================
Null y medida por signo para la estabilidad del eje (re-review 2026-11-29, N1).

Por transición t -> t+1 (25 snapshots semestrales):
  r_obs        |corr(u_t, u_t+1)| sobre actores comunes (la medida de la tesis)
  r_null       media de r con signos permutados en ambos snapshots (1000 perm)
  r_unsigned   r calculado sobre |A| (centralidad, sin signos): referencia de
               cuánto de r reflejaría solo la persistencia de los hubs
  side_obs     acuerdo de bloque (signed_cleavage.metrics.temporal.side_agreement)
  side_null    media del acuerdo de bloque bajo el mismo null
  p_r, p_side  P(null >= obs)
Además, por periodo, |corr(u, u_|A|)|: cuánto se parece el eje a la centralidad.

Salida: results/analysis_stability_null.csv
Uso:    set PYTHONIOENCODING=utf-8 && python scripts/analysis_stability_null.py
"""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pandas as pd

from signed_cleavage.data.mart import load_interactions
from signed_cleavage.graph.builder import build_snapshots, sparse_adjacency_matrix
from signed_cleavage.metrics.temporal import (_principal_eigvec, eigvec_abs_corr,
                                    permute_signs, side_agreement)
from signed_cleavage.paths import RESULTS_DIR as RESULTS

N_PERM, SEED = 1000, 42


def main() -> None:
    rng = np.random.default_rng(SEED)
    df = load_interactions()
    with contextlib.redirect_stdout(io.StringIO()):
        snaps = build_snapshots(df, window="semester", sign_rule="sum", k_min=3)
    P = sorted(snaps)
    mats = {p: sparse_adjacency_matrix(snaps[p]) for p in P}
    U = {p: _principal_eigvec(mats[p][0]) for p in P}
    Uabs = {p: _principal_eigvec(abs(mats[p][0]).astype(float)) for p in P}

    rows = []
    for a, b in zip(P[:-1], P[1:]):
        (Aa, na), (Ab, nb) = mats[a], mats[b]
        r_obs = eigvec_abs_corr(U[a], na, U[b], nb)
        s_obs = side_agreement(U[a], na, U[b], nb)
        rn, sn = np.empty(N_PERM), np.empty(N_PERM)
        for k in range(N_PERM):
            ua = _principal_eigvec(permute_signs(Aa, rng))
            ub = _principal_eigvec(permute_signs(Ab, rng))
            rn[k] = eigvec_abs_corr(ua, na, ub, nb)
            sn[k] = side_agreement(ua, na, ub, nb)
        rows.append({
            "period": a, "period_next": b,
            "r_obs": round(r_obs, 4), "r_null": round(float(np.nanmean(rn)), 4),
            "r_unsigned": round(eigvec_abs_corr(Uabs[a], na, Uabs[b], nb), 4),
            "p_r": (np.sum(rn >= r_obs) + 1) / (N_PERM + 1),
            "side_obs": round(s_obs, 4), "side_null": round(float(np.nanmean(sn)), 4),
            "p_side": (np.sum(sn >= s_obs) + 1) / (N_PERM + 1),
            "corr_axis_centrality_t": round(abs(np.corrcoef(U[a], Uabs[a])[0, 1]), 4),
        })
        print(f"{a}->{b}: r={r_obs:.2f} (null {np.nanmean(rn):.2f}, |A| {rows[-1]['r_unsigned']:.2f}) "
              f"lado={s_obs:.2f} (null {np.nanmean(sn):.2f})")

    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "analysis_stability_null.csv", index=False)
    print(f"\nr medio {d.r_obs.mean():.3f} | null {d.r_null.mean():.3f} | sin signo {d.r_unsigned.mean():.3f}"
          f" | p<0,05 en {(d.p_r < 0.05).sum()}/{len(d)}")
    print(f"acuerdo de bloque medio {d.side_obs.mean():.3f} | null {d.side_null.mean():.3f}"
          f" | p<0,05 en {(d.p_side < 0.05).sum()}/{len(d)}; mínimo {d.side_obs.min():.2f} "
          f"en {d.loc[d.side_obs.idxmin(), 'period']}->{d.loc[d.side_obs.idxmin(), 'period_next']}")
    print(f"|corr(eje, centralidad)| medio dentro de periodo: {d.corr_axis_centrality_t.mean():.3f}")
    print(f"-> {RESULTS / 'analysis_stability_null.csv'}")


if __name__ == "__main__":
    main()
