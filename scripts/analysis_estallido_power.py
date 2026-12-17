"""
scripts/analysis_estallido_power.py
===================================
Potencia de la serie de estabilidad frente al estallido (revisión 2026-12-10, PR-06).

Para el acuerdo de bloque (side_obs) y r (r_obs) de
results/analysis_stability_null.csv, en las transiciones 2019-H1->2019-H2 y
2019-H2->2020-H1: rango y percentil entre las 24 transiciones, z, intervalo
de predicción leave-one-out al 95 % y la caída mínima detectable (MDE) al 5 %
unilateral con la DE de las otras transiciones (potencia 50 % y 80 %).

Además, la fracción de actores de los bloques en t+1 que no estaban en t
(todos y la mitad más implicada), en las transiciones 2019-H1 ... 2021-H2
frente a las demás (Mann-Whitney bilateral, descriptivo).

Salida: results/analysis_estallido_power.csv (filas metric = side_obs | r_obs
        | new_frac_all | new_frac_top)
Uso:    set PYTHONIOENCODING=utf-8 && python scripts/analysis_estallido_power.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from signed_cleavage.data.mart import load_interactions
from signed_cleavage.metrics.axis_diagnostics import (new_actor_fraction, semester_matrices,
                                            transition_position)
from signed_cleavage.metrics.temporal import _principal_eigvec
from signed_cleavage.paths import RESULTS_DIR as RESULTS

TARGETS = ["2019-H1", "2019-H2"]               # transiciones 2019-H1->H2 y 2019-H2->2020-H1
WINDOW = ("2019-H1", "2021-H2")                # transiciones con origen en [2019-H1, 2021-H1]


def main() -> None:
    st = pd.read_csv(RESULTS / "analysis_stability_null.csv")
    rows = []
    for metric in ["side_obs", "r_obs"]:
        for p in TARGETS:
            idx = int(np.flatnonzero(st.period == p)[0])
            pos = transition_position(st[metric].to_numpy(), idx)
            rows.append({"metric": metric, "transition": f"{p}->{st.period_next[idx]}",
                         **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in pos.items()}})
            print(f"{metric} {p}: {pos['value']:.3f}  rango {pos['rank_low']}/{pos['n']} "
                  f"(pct {pos['percentile']:.0f})  z={pos['z']:+.2f}  IP95 LOO "
                  f"[{pos['pi_lo']:.3f}, {pos['pi_hi']:.3f}]  MDE50={pos['mde_50']:.3f} "
                  f"MDE80={pos['mde_80']:.3f}  caída obs={pos['drop']:+.3f}")
    for metric in ["side_obs", "r_obs"]:
        print(f"  {metric}: media {st[metric].mean():.3f}, DE {st[metric].std(ddof=1):.3f}")

    # Fracción de actores nuevos en los bloques de t+1
    df = load_interactions()
    P, mats = semester_matrices(df)
    U = {p: _principal_eigvec(mats[p][0]) for p in P}
    nf = []
    for a, b in zip(P[:-1], P[1:]):
        nf.append({"period": a, "period_next": b,
                   "all": new_actor_fraction(U[a], mats[a][1], U[b], mats[b][1]),
                   "top": new_actor_fraction(U[a], mats[a][1], U[b], mats[b][1],
                                             implicated_only=True)})
    nf = pd.DataFrame(nf)
    inwin = (nf.period >= WINDOW[0]) & (nf.period_next <= WINDOW[1])
    for col in ["all", "top"]:
        w, o = nf.loc[inwin, col], nf.loc[~inwin, col]
        p = mannwhitneyu(w, o, alternative="two-sided").pvalue
        rows.append({"metric": f"new_frac_{col}",
                     "transition": f"{WINDOW[0]}..{WINDOW[1]} (n={inwin.sum()}) vs resto (n={(~inwin).sum()})",
                     "n": len(nf), "value": round(w.mean(), 4), "mean_others": round(o.mean(), 4),
                     "sd_others": round(o.std(ddof=1), 4), "p_mw_two_sided": round(p, 4),
                     "detail": ";".join(f"{a}:{v:.3f}" for a, v in zip(nf.period, nf[col]))})
        print(f"actores nuevos ({col}): ventana {w.mean():.3f} [{w.min():.2f}-{w.max():.2f}] "
              f"vs resto {o.mean():.3f} [{o.min():.2f}-{o.max():.2f}]  MW p={p:.3f}")
        print("   " + "  ".join(f"{a}:{v:.2f}" for a, v in zip(nf.period, nf[col])))

    out = RESULTS / "analysis_estallido_power.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
