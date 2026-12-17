"""
scripts/analysis_stability_lags.py
==================================
Estabilidad del eje con desfase k y nulls más exigentes (revisión 2026-12-10, PR-05).

Para cada par (t, t+k), k = 1, 2, 4, 8 semestres, entre actores comunes:
  side_obs, r_obs   acuerdo de bloque y |corr(u_t, u_t+k)| (signed_cleavage.metrics.temporal)
  *_nullA           null de la tesis: signos permutados en t y en t+k (1000 perm;
                    las permutaciones de cada snapshot se generan una vez y se
                    reusan en todos los pares que lo contienen)
  *_nullB           signos permutados solo en t+k; u_t observado (lo pedido en
                    la revisión: "conservar la bipartición de t")
  *_nullC           null de identidad: u_t observado y u_t+k observado, pero
                    con las entradas de u_t+k permutadas entre actores del mismo
                    decil de grado de t+k (1000 perm). Conserva la bipartición,
                    su nitidez y la relación grado-lado de AMBOS periodos; solo
                    destruye quién ocupa cada lado
                    (signed_cleavage.metrics.axis_diagnostics.degree_stratified_relabel)
  *_nullD           magnitud persistente, lado aleatorio: u_t observado y u_t+k
                    con |u_i| de cada actor intacto y los lados permutados entre
                    actores (1000 perm; signed_cleavage.metrics.axis_diagnostics.side_shuffle).
                    Es el null exigente para r: la persistencia de la magnitud
                    (centralidad en el eje) queda dentro del null
  p_*               P(null >= obs), (b + 1) / (N + 1)

Nota: con k = 1, side_obs y r_obs coinciden con analysis_stability_null.csv;
los nulls A no coinciden draw a draw (otro orden de semillas).

Salida: results/analysis_stability_lags.csv
Uso:    set PYTHONIOENCODING=utf-8 && python scripts/analysis_stability_lags.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from signed_cleavage.data.mart import load_interactions
from signed_cleavage.metrics.axis_diagnostics import (degree_stratified_relabel, semester_matrices,
                                            side_shuffle)
from signed_cleavage.metrics.temporal import (_principal_eigvec, eigvec_abs_corr,
                                    permute_signs, side_agreement)
from signed_cleavage.paths import RESULTS_DIR as RESULTS

N_PERM, SEED = 1000, 42
LAGS = (1, 2, 4, 8)


def _pval(null: np.ndarray, obs: float) -> float:
    null = null[~np.isnan(null)]
    return float((np.sum(null >= obs) + 1) / (len(null) + 1))


def main() -> None:
    rng = np.random.default_rng(SEED)
    df = load_interactions()
    P, mats = semester_matrices(df)
    U = {p: _principal_eigvec(mats[p][0]) for p in P}
    print(f"precomputando {N_PERM} permutaciones de signos por snapshot ...")
    E = {p: [_principal_eigvec(permute_signs(mats[p][0], rng)) for _ in range(N_PERM)] for p in P}

    rows = []
    for k in LAGS:
        for i in range(len(P) - k):
            a, b = P[i], P[i + k]
            (Aa, na), (Ab, nb) = mats[a], mats[b]
            s_obs = side_agreement(U[a], na, U[b], nb)
            r_obs = eigvec_abs_corr(U[a], na, U[b], nb)
            sA = np.array([side_agreement(E[a][j], na, E[b][j], nb) for j in range(N_PERM)])
            rA = np.array([eigvec_abs_corr(E[a][j], na, E[b][j], nb) for j in range(N_PERM)])
            sB = np.array([side_agreement(U[a], na, E[b][j], nb) for j in range(N_PERM)])
            rB = np.array([eigvec_abs_corr(U[a], na, E[b][j], nb) for j in range(N_PERM)])
            rngC = np.random.default_rng([SEED, k, i])
            C = [degree_stratified_relabel(U[b], Ab, rngC) for _ in range(N_PERM)]
            sC = np.array([side_agreement(U[a], na, c, nb) for c in C])
            rC = np.array([eigvec_abs_corr(U[a], na, c, nb) for c in C])
            D = [side_shuffle(U[b], rngC) for _ in range(N_PERM)]
            sD = np.array([side_agreement(U[a], na, c, nb) for c in D])
            rD = np.array([eigvec_abs_corr(U[a], na, c, nb) for c in D])
            rows.append({
                "k": k, "period": a, "period_k": b, "n_common": len(set(na) & set(nb)),
                "side_obs": s_obs, "side_nullA": np.nanmean(sA), "p_side_A": _pval(sA, s_obs),
                "side_nullB": np.nanmean(sB), "p_side_B": _pval(sB, s_obs),
                "side_nullC": np.nanmean(sC), "side_nullC_q95": np.nanquantile(sC, 0.95),
                "p_side_C": _pval(sC, s_obs),
                "r_obs": r_obs, "r_nullA": np.nanmean(rA), "p_r_A": _pval(rA, r_obs),
                "r_nullB": np.nanmean(rB), "p_r_B": _pval(rB, r_obs),
                "r_nullC": np.nanmean(rC), "p_r_C": _pval(rC, r_obs),
                "side_nullD": np.nanmean(sD), "p_side_D": _pval(sD, s_obs),
                "r_nullD": np.nanmean(rD), "r_nullD_q95": np.nanquantile(rD, 0.95),
                "p_r_D": _pval(rD, r_obs),
            })
    d = pd.DataFrame(rows).round(4)
    out = RESULTS / "analysis_stability_lags.csv"
    d.to_csv(out, index=False)

    for k, g in d.groupby("k"):
        n = len(g)
        print(f"k={k} (n={n}, actores comunes mediana {g.n_common.median():.0f}): "
              f"lado {g.side_obs.mean():.3f} [mín {g.side_obs.min():.2f}] | "
              f"nullA {g.side_nullA.mean():.3f} ({(g.p_side_A < .05).sum()}/{n}) | "
              f"nullB {g.side_nullB.mean():.3f} ({(g.p_side_B < .05).sum()}/{n}) | "
              f"nullC {g.side_nullC.mean():.3f} ({(g.p_side_C < .05).sum()}/{n}) | "
              f"nullD {g.side_nullD.mean():.3f} ({(g.p_side_D < .05).sum()}/{n})")
        print(f"      r {g.r_obs.mean():.3f} | nullA {g.r_nullA.mean():.3f} ({(g.p_r_A < .05).sum()}/{n}) | "
              f"nullB {g.r_nullB.mean():.3f} ({(g.p_r_B < .05).sum()}/{n}) | "
              f"nullC {g.r_nullC.mean():.3f} ({(g.p_r_C < .05).sum()}/{n}) | "
              f"nullD {g.r_nullD.mean():.3f} ({(g.p_r_D < .05).sum()}/{n})")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
