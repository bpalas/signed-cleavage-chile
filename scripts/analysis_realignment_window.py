"""
scripts/analysis_realignment_window.py
======================================
H05 (exploratoria, post hoc): la ventana 2015-2017 como realineamiento.

Cuatro medidas por periodo, todas ya calculadas por otros scripts:
  kappa     unidimensionalidad espectral      (analysis_kappa.csv)
  POL_e     polarización por arista           (analysis_pol_size.csv)
  r_obs     estabilidad del eje t -> t+1      (analysis_stability_null.csv)
  side_obs  acuerdo de bloque t -> t+1        (analysis_stability_null.csv)
Valores bajos = conflicto menos organizado por un solo eje persistente.

Índice compuesto: media de las cuatro medidas estandarizadas (z) por periodo
(sin r/side en el último periodo, que no tiene transición siguiente).
Se compara la ventana 2015-H1..2017-H2 (6 periodos) con:
  (a) todas las ventanas contiguas de 6 periodos (¿es la de menor índice?);
  (b) 10000 conjuntos aleatorios de 6 periodos (p descriptivo: la ventana se
      eligió mirando los datos, así que no es un test confirmatorio).
Más un Mann-Whitney por medida (ventana vs resto).

Salida: results/analysis_realignment_window.csv (por periodo) + consola.
Uso:    set PYTHONIOENCODING=utf-8 && python scripts/analysis_realignment_window.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from signed_cleavage.paths import RESULTS_DIR as RESULTS

WINDOW = ("2015-H1", "2017-H2")
MEASURES = ["kappa", "POL_e", "r_obs", "side_obs"]
SEED, N_PERM = 42, 10000


def main() -> None:
    k = pd.read_csv(RESULTS / "analysis_kappa.csv")[["period", "kappa"]]
    pe = pd.read_csv(RESULTS / "analysis_pol_size.csv")[["period", "POL_e"]]
    st = pd.read_csv(RESULTS / "analysis_stability_null.csv")[["period", "r_obs", "side_obs"]]
    d = k.merge(pe, on="period").merge(st, on="period", how="left").sort_values("period")
    for m in MEASURES:
        d["z_" + m] = (d[m] - d[m].mean()) / d[m].std()
    d["composite"] = d[["z_" + m for m in MEASURES]].mean(axis=1, skipna=True)
    d["in_window"] = d["period"].between(*WINDOW)
    d.to_csv(RESULTS / "analysis_realignment_window.csv", index=False)

    w = d["in_window"].to_numpy()
    L = int(w.sum())
    comp = d["composite"].to_numpy()
    obs = comp[w].mean()
    wins = [(d["period"].iloc[i], d["period"].iloc[i + L - 1], comp[i:i + L].mean())
            for i in range(len(d) - L + 1)]
    wins.sort(key=lambda t: t[2])
    rng = np.random.default_rng(SEED)
    null = np.array([comp[rng.choice(len(d), L, replace=False)].mean() for _ in range(N_PERM)])
    p = (np.sum(null <= obs) + 1) / (N_PERM + 1)

    print(d[["period"] + MEASURES + ["composite"]].round(3).to_string(index=False))
    print(f"\nÍndice compuesto en la ventana {WINDOW[0]}–{WINDOW[1]}: {obs:.2f} "
          f"(resto {comp[~w].mean():.2f}); p descriptivo vs 6 periodos al azar = {p:.4f}")
    print("Ventanas contiguas de", L, "periodos con menor índice:")
    for a, b, v in wins[:3]:
        print(f"  {a}–{b}: {v:.2f}")
    for m in MEASURES:
        x = d.loc[w, m].dropna(); y = d.loc[~w, m].dropna()
        u = mannwhitneyu(x, y, alternative="less")
        print(f"{m:9s} ventana {x.mean():.3f} vs resto {y.mean():.3f}  MW p={u.pvalue:.4f}")


if __name__ == "__main__":
    main()
