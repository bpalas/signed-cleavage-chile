"""
scripts/analysis_pol_trend.py
=============================
Tendencia temporal de POL_e (y de CC^-): implementación única (absorbe a la
antigua analysis_pole_trend.py).

(1) Tabla de especificaciones. OLS  y_t = b0 + b1·años_t + g'·z_t + e_t  con
    errores de Newey–West (Bartlett, L = floor(4(n/100)^(2/9)) = 2 para
    n = 25), corrección n/(n−k) e IC/p con t(n−k). Controles de tamaño z_t:
        ninguno | log m | log n | log m + log n | log(2m/n)  (densidad)
    m = aristas y n = nodos del semestre. Para las series a tamaño fijo
    (POL_e@M) los controles usan el m y el n del semestre original.
(2) Mann–Kendall sobre cada serie (τ crudo) y sobre los residuos de
    y ~ log m (τ parcial), con y sin la corrección por autocorrelación de
    Hamed y Rao (1998).
(3) Series a tamaño fijo de analysis_pol_fixed_size.py: M = 600 (principal),
    M = 600 con tope de 265 nodos activos, M = 290 (sensibilidad). Se reporta
    su correlación con n_nodos y n_aristas del semestre original.

Series: POL_e, CC_neg (analysis_pol_size.csv); POL_e − null de procedimiento
(analysis_cl1_bipartition_null.csv); POL_e@M (analysis_pol_fixed_size_*.csv,
si existen: correr analysis_pol_fixed_size.py antes).

Salida: results/analysis_pol_trend.csv        (una fila por serie: τ, MK, HR)
        results/analysis_pol_trend_specs.csv  (serie × especificación)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from signed_cleavage.metrics.trend import mann_kendall, ols_hac, residualize, sen_slope
from signed_cleavage.paths import RESULTS_DIR as RESULTS

FIXED_SIZE = {                      # serie -> CSV de analysis_pol_fixed_size.py
    "POL_e@600": "analysis_pol_fixed_size_M600.csv",
    "POL_e@600_N265": "analysis_pol_fixed_size_M600_N265.csv",
    "POL_e@290": "analysis_pol_fixed_size_M290.csv",
}
SPECS = {                           # nombre -> columnas de control
    "ninguno": [],
    "log_m": ["log_m"],
    "log_n": ["log_n"],
    "log_m+log_n": ["log_m", "log_n"],
    "log_densidad": ["log_dens"],
}


def years_since_start(period: pd.Series) -> np.ndarray:
    y = period.str[:4].astype(int) + np.where(period.str.endswith("H2"), 0.5, 0.0)
    return (y - 2014.0).to_numpy(float)


def load_series() -> dict[str, pd.DataFrame]:
    base = pd.read_csv(RESULTS / "analysis_pol_size.csv").sort_values("period")
    size = base[["period", "n_nodes", "n_edges"]]
    out = {"POL_e": size.merge(base[["period", "POL_e"]].rename(columns={"POL_e": "y"})),
           "CC_neg": size.merge(base[["period", "CC_neg"]].rename(columns={"CC_neg": "y"}))}
    nul = RESULTS / "analysis_cl1_bipartition_null.csv"
    if nul.exists():
        z = pd.read_csv(nul)
        z["y"] = z["POL_e_obs"] - z["POL_e_null"]
        out["POL_e-null"] = size.merge(z[["period", "y"]], on="period")
    for name, fname in FIXED_SIZE.items():
        if (RESULTS / fname).exists():
            f = pd.read_csv(RESULTS / fname)[["period", "POL_e_M"]]
            out[name] = size.merge(f.rename(columns={"POL_e_M": "y"}), on="period")
    for d in out.values():
        d["years"] = years_since_start(d["period"])
        d["log_m"] = np.log(d["n_edges"].astype(float))
        d["log_n"] = np.log(d["n_nodes"].astype(float))
        d["log_dens"] = np.log(2 * d["n_edges"] / d["n_nodes"])
    return out


def spec_rows(name: str, d: pd.DataFrame) -> list[dict]:
    rows = []
    y = d["y"].to_numpy(float)
    for spec, ctrls in SPECS.items():
        X = np.column_stack([np.ones(len(d)), d["years"]] + [d[c] for c in ctrls])
        h = ols_hac(y, X)
        row = {"series": name, "spec": spec, "slope_per_year": h.beta[1],
               "se": h.se[1], "ci95_low": h.ci_low[1], "ci95_high": h.ci_high[1],
               "t": h.tval[1], "p": h.p[1], "n": h.n, "df": h.df, "lags": h.lags,
               "change_total": h.beta[1] * (d["years"].max() - d["years"].min())}
        for j, c in enumerate(ctrls, start=2):
            row[f"coef_{c}"] = h.beta[j]
            row[f"p_{c}"] = h.p[j]
        rows.append(row)
    return rows


def trend_row(name: str, d: pd.DataFrame) -> dict:
    y = d["y"].to_numpy(float)
    t = d["years"].to_numpy(float)
    tau_b, p_b = kendalltau(t, y)
    mk = mann_kendall(y)
    mk_r = mann_kendall(residualize(y, d["log_m"]))
    mk_n = mann_kendall(residualize(y, d["log_n"]))
    yc = y - y.mean()
    return {"series": name, "n": len(d),
            "kendall_tau_raw": tau_b, "p_raw": p_b,
            "mk_tau": mk.tau, "mk_p": mk.p, "mk_p_hamed_rao": mk.p_hr,
            "mk_hr_factor": mk.n_ns,
            "mk_tau_resid_log_m": mk_r.tau, "mk_p_resid_log_m": mk_r.p,
            "mk_p_resid_log_m_hamed_rao": mk_r.p_hr,
            "mk_tau_resid_log_n": mk_n.tau, "mk_p_resid_log_n": mk_n.p,
            "mk_p_resid_log_n_hamed_rao": mk_n.p_hr,
            "ar1": float(yc[1:] @ yc[:-1] / (yc @ yc)),
            "sen_slope_per_year": 2 * sen_slope(y),   # 2 semestres por año
            "corr_n_nodes": float(np.corrcoef(y, d["n_nodes"])[0, 1]),
            "corr_n_edges": float(np.corrcoef(y, d["n_edges"])[0, 1])}


def main() -> None:
    series = load_series()
    specs = pd.DataFrame([r for k, d in series.items() for r in spec_rows(k, d)])
    trend = pd.DataFrame([trend_row(k, d) for k, d in series.items()])
    specs.to_csv(RESULTS / "analysis_pol_trend_specs.csv", index=False)
    trend.to_csv(RESULTS / "analysis_pol_trend.csv", index=False)
    with pd.option_context("display.width", 200):
        print(specs[["series", "spec", "slope_per_year", "se", "ci95_low",
                     "ci95_high", "p", "n"]].round(4).to_string(index=False))
        print()
        print(trend.round(4).T.to_string())
    print(f"-> {RESULTS / 'analysis_pol_trend_specs.csv'}")
    print(f"-> {RESULTS / 'analysis_pol_trend.csv'}")


if __name__ == "__main__":
    main()
