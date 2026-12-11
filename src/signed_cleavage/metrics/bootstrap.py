"""
metrics/bootstrap.py
====================
Intervalos de confianza bootstrap (percentil) para medias sobre unidades
(semestres, transiciones, temas) y para estadísticos por unidad con
remuestreo dentro de cada unidad (p. ej. actores dentro de semestres).

    paired_mean_ci   remuestrea unidades con reemplazo y devuelve el IC de la
                     media de cada columna y de la diferencia obs − null con
                     los MISMOS índices (bootstrap pareado)
    within_unit_ci   remuestrea con reemplazo los elementos de cada unidad,
                     recalcula el estadístico por unidad y promedia sobre
                     unidades (las unidades quedan fijas)
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np


def _pct(draws: np.ndarray, level: float) -> tuple[float, float]:
    a = (1 - level) / 2
    return float(np.quantile(draws, a)), float(np.quantile(draws, 1 - a))


def paired_mean_ci(obs, null=None, n_boot: int = 10_000, seed: int = 42,
                   level: float = 0.95) -> dict:
    """IC percentil de mean(obs), mean(null) y mean(obs − null) remuestreando unidades."""
    obs = np.asarray(obs, dtype=float)
    keep = ~np.isnan(obs)
    if null is not None:
        null = np.asarray(null, dtype=float)
        keep &= ~np.isnan(null)
        null = null[keep]
    obs = obs[keep]
    n = len(obs)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    out = {"n_units": n, "obs_mean": float(obs.mean())}
    out["obs_lo"], out["obs_hi"] = _pct(obs[idx].mean(axis=1), level)
    if null is not None:
        out["null_mean"] = float(null.mean())
        out["null_lo"], out["null_hi"] = _pct(null[idx].mean(axis=1), level)
        d = obs - null
        out["diff_mean"] = float(d.mean())
        out["diff_lo"], out["diff_hi"] = _pct(d[idx].mean(axis=1), level)
    return out


def within_unit_ci(groups: Sequence, stat: Callable, n_boot: int = 10_000,
                   seed: int = 42, level: float = 0.95) -> dict:
    """
    groups: secuencia de arrays (uno por unidad; filas = elementos remuestreables).
    stat:   función array -> float aplicada a cada unidad remuestreada.
    Devuelve la media observada del estadístico sobre unidades y su IC.
    """
    rng = np.random.default_rng(seed)
    groups = [np.asarray(g) for g in groups]
    obs = float(np.mean([stat(g) for g in groups]))
    draws = np.empty(n_boot)
    for b in range(n_boot):
        draws[b] = np.mean([stat(g[rng.integers(0, len(g), len(g))]) for g in groups])
    lo, hi = _pct(draws, level)
    return {"n_units": len(groups), "obs_mean": obs, "obs_lo": lo, "obs_hi": hi}
