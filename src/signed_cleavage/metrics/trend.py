"""
signed_cleavage.metrics.trend
===================
Tests de tendencia para series cortas y autocorrelacionadas (25 semestres).

- ``ols_hac``: OLS con errores de Newey–West (kernel de Bartlett), corrección
  de muestra pequeña n/(n−k) e inferencia con t de n−k grados de libertad
  (no ±1,96: con n=25 la diferencia es de ~6 % en la semiamplitud del IC).
- ``newey_west_lags``: regla floor(4 (n/100)^(2/9)) (Newey y West, 1994).
- ``mann_kendall``: test de Mann–Kendall con la corrección de varianza por
  autocorrelación de Hamed y Rao (1998): se quita la tendencia de Sen, se
  calculan las autocorrelaciones de los rangos de la serie sin tendencia, se
  conservan solo las significativas al 5 % y se infla Var(S) por
  n/n* = 1 + 2/(n(n−1)(n−2)) · Σ_k (n−k)(n−k−1)(n−k−2) ρ_k.
- ``sen_slope``: pendiente de Theil–Sen.

Implementación propia (no dependemos de statsmodels ni pymannkendall); la
variante de Hamed–Rao replica ``pymannkendall.hamed_rao_modification_test``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm, rankdata, t as tdist


# --------------------------------------------------------------------------- #
# OLS con errores HAC
# --------------------------------------------------------------------------- #
def newey_west_lags(n: int) -> int:
    """Rezagos de Newey–West: floor(4 (n/100)^(2/9)). Para n=25 da 2."""
    return int(np.floor(4 * (n / 100) ** (2 / 9)))


@dataclass
class HACResult:
    beta: np.ndarray
    se: np.ndarray
    tval: np.ndarray
    p: np.ndarray
    ci_low: np.ndarray
    ci_high: np.ndarray
    df: int
    lags: int
    n: int


def ols_hac(y, X, lags: int | None = None, small_sample: bool = True,
            level: float = 0.95) -> HACResult:
    """OLS con varianza de Newey–West e IC/p con t(n−k).

    ``X`` debe incluir la columna de unos si se quiere intercepto.
    ``small_sample`` multiplica la varianza por n/(n−k).
    """
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    n, k = X.shape
    if lags is None:
        lags = newey_west_lags(n)
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    u = y - X @ beta
    Xu = X * u[:, None]
    S = Xu.T @ Xu
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1)
        G = Xu[lag:].T @ Xu[:-lag]
        S += w * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    if small_sample:
        V = V * n / (n - k)
    se = np.sqrt(np.diag(V))
    df = n - k
    tval = beta / se
    p = 2 * tdist.sf(np.abs(tval), df)
    half = tdist.ppf(0.5 + level / 2, df) * se
    return HACResult(beta=beta, se=se, tval=tval, p=p, ci_low=beta - half,
                     ci_high=beta + half, df=df, lags=lags, n=n)


# --------------------------------------------------------------------------- #
# Mann–Kendall con corrección de Hamed–Rao
# --------------------------------------------------------------------------- #
def _mk_s(x: np.ndarray) -> float:
    d = np.sign(x[None, :] - x[:, None])
    return float(np.triu(d, 1).sum())


def _mk_var_s(x: np.ndarray) -> float:
    n = len(x)
    _, counts = np.unique(x, return_counts=True)
    ties = counts[counts > 1]
    return (n * (n - 1) * (2 * n + 5)
            - float(np.sum(ties * (ties - 1) * (2 * ties + 5)))) / 18.0


def sen_slope(x) -> float:
    """Pendiente de Theil–Sen por unidad de índice."""
    x = np.asarray(x, dtype=float)
    i, j = np.triu_indices(len(x), 1)
    return float(np.median((x[j] - x[i]) / (j - i)))


def _acf(x: np.ndarray, nlags: int) -> np.ndarray:
    x = x - x.mean()
    denom = float(x @ x)
    if denom == 0:                       # serie constante: sin autocorrelación
        return np.r_[1.0, np.zeros(nlags)]
    return np.array([1.0] + [float(x[k:] @ x[:-k]) / denom for k in range(1, nlags + 1)])


@dataclass
class MKResult:
    tau: float          # S / (n(n−1)/2)  (tau-a)
    s: float
    var_s: float        # Var(S) sin corregir
    z: float
    p: float            # bilateral, sin corrección
    var_s_hr: float     # Var(S) corregida por Hamed–Rao
    z_hr: float
    p_hr: float         # bilateral, Hamed–Rao
    n_ns: float         # factor n/n* (>1 = autocorrelación positiva)
    n: int


def _z_from_s(s: float, var_s: float) -> float:
    if s > 0:
        return (s - 1) / np.sqrt(var_s)
    if s < 0:
        return (s + 1) / np.sqrt(var_s)
    return 0.0


def mann_kendall(x, alpha: float = 0.05) -> MKResult:
    """Mann–Kendall con y sin la corrección de Hamed y Rao (1998).

    Las autocorrelaciones de rango se usan solo si |ρ_k| > z_{1−α/2}/√n.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    s = _mk_s(x)
    var_s = _mk_var_s(x)
    z = _z_from_s(s, var_s)
    p = 2 * norm.sf(abs(z))

    detr = x - np.arange(1, n + 1) * sen_slope(x)
    ranks = rankdata(detr)
    rho = _acf(ranks, n - 1)
    bound = norm.ppf(1 - alpha / 2) / np.sqrt(n)
    acc = 0.0
    for k in range(1, n - 1):
        if abs(rho[k]) > bound:
            acc += (n - k) * (n - k - 1) * (n - k - 2) * rho[k]
    n_ns = 1 + 2 * acc / (n * (n - 1) * (n - 2))
    var_hr = var_s * n_ns
    z_hr = _z_from_s(s, var_hr) if var_hr > 0 else float("nan")
    p_hr = 2 * norm.sf(abs(z_hr)) if var_hr > 0 else float("nan")
    return MKResult(tau=s / (0.5 * n * (n - 1)), s=s, var_s=var_s, z=z, p=p,
                    var_s_hr=var_hr, z_hr=z_hr, p_hr=p_hr, n_ns=n_ns, n=n)


def residualize(y, Z) -> np.ndarray:
    """Residuos de y regresado (con intercepto) en las columnas de Z."""
    y = np.asarray(y, dtype=float)
    Z = np.column_stack([np.ones(len(y)), np.asarray(Z, dtype=float)])
    return y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
