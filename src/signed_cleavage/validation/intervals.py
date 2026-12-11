"""Intervalos de confianza binomiales para las cifras de validación de la Capa 1.

- `binomial_ci`: Wilson (sin corrección de continuidad) y Clopper–Pearson
  (exacto), bilaterales, vía scipy.
- `zero_event_upper`: cota superior de una tasa con 0 eventos en n ensayos:
  regla de tres (3/n, aproximación de la cota unilateral al 95 %), la cota
  exacta unilateral 1 - alpha^(1/n) y la bilateral de Clopper–Pearson
  1 - (alpha/2)^(1/n).
"""

from __future__ import annotations

from scipy.stats import binomtest


def binomial_ci(k: int, n: int, confidence: float = 0.95) -> dict:
    """IC bilateral de k/n por Wilson y Clopper–Pearson."""
    r = binomtest(k, n)
    w = r.proportion_ci(confidence_level=confidence, method="wilson")
    cp = r.proportion_ci(confidence_level=confidence, method="exact")
    return {"k": k, "n": n, "p_hat": k / n,
            "wilson_low": float(w.low), "wilson_high": float(w.high),
            "cp_low": float(cp.low), "cp_high": float(cp.high)}


def zero_event_upper(n: int, alpha: float = 0.05) -> dict:
    """Cotas superiores de la tasa de error cuando se observan 0 errores en n."""
    return {"n": n,
            "rule_of_three": 3.0 / n,
            "exact_one_sided": 1.0 - alpha ** (1.0 / n),
            "cp_two_sided": 1.0 - (alpha / 2.0) ** (1.0 / n)}
