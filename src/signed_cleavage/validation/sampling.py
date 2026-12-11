"""Utilidades para armar planillas de validación humana desde el crudo.

- `BottomKSampler`: muestreo uniforme sin reemplazo sobre un archivo leído por
  chunks (cada fila recibe una clave aleatoria; se conservan las k menores por
  estrato). A diferencia de tomar los primeros chunks, no hereda el orden del
  archivo (p. ej. orden temporal).
- `context_window`: fragmento del artículo centrado en la cita de evidencia,
  para que el anotador vea la cita en su contexto.
"""

from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd

_KEY = "_rand_key"


class BottomKSampler:
    """Muestra uniforme de `k` filas por estrato a partir de chunks sucesivos."""

    def __init__(self, k: int, strata: list[str], seed: int = 42) -> None:
        self.k = k
        self.strata = strata
        self.rng = np.random.default_rng(seed)
        self._kept: pd.DataFrame | None = None
        self.n_seen = 0

    def update(self, chunk: pd.DataFrame) -> None:
        if chunk.empty:
            return
        chunk = chunk.copy()
        chunk[_KEY] = self.rng.random(len(chunk))
        self.n_seen += len(chunk)
        both = chunk if self._kept is None else pd.concat([self._kept, chunk])
        self._kept = (both.sort_values(_KEY)
                      .groupby(self.strata, observed=True, sort=False)
                      .head(self.k))

    def result(self) -> pd.DataFrame:
        if self._kept is None:
            return pd.DataFrame()
        return self._kept.drop(columns=_KEY).reset_index(drop=True)


_QUOTES = re.compile(r"[\"'“”«»‘’]")


def _flat(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s)).strip()


def _body_key(flat: str) -> str:
    """Clave de búsqueda del cuerpo: misma longitud que `flat` (posiciones válidas)."""
    return _QUOTES.sub(" ", flat).lower()


def _ev_key(evidence: str) -> str:
    """Clave de búsqueda de la evidencia: sin comillas y con espacios colapsados."""
    return re.sub(r"\s+", " ", _QUOTES.sub(" ", _flat(evidence))).strip().lower()


def _find(body_n: str, ev_n: str, win: int = 30, step: int = 15) -> int:
    """Posición aproximada del inicio de la evidencia en el cuerpo, o -1.

    Prueba la evidencia completa (primeros 60 caracteres) y luego ventanas de
    `win` caracteres: el LLM a veces recorta o une fragmentos de la cita.
    """
    if not ev_n:
        return -1
    pos = body_n.find(ev_n[:60])
    if pos >= 0:
        return pos
    for i in range(0, max(1, len(ev_n) - win + 1), step):
        probe = ev_n[i:i + win]
        if len(probe) < 20:
            break
        pos = body_n.find(probe)
        if pos >= 0:
            return max(0, pos - i)
    return -1


def context_window(body: str, evidence: str, width: int = 1200) -> tuple[str, bool]:
    """Devuelve (fragmento, encontrada).

    Si la evidencia aparece en el cuerpo (sin mayúsculas ni comillas, con
    espacios normalizados; completa o por ventanas de 30 caracteres), el
    fragmento se centra en ella; si no, se devuelve el inicio del artículo.
    """
    body = "" if pd.isna(body) else str(body)
    evidence = "" if pd.isna(evidence) else str(evidence)
    flat = _flat(body)
    ev_n = _ev_key(evidence)
    pos = _find(_body_key(flat), ev_n)
    if pos < 0:
        return flat[:width], False
    center = pos + min(len(ev_n), width) // 2
    start = max(0, min(center - width // 2, len(flat) - width))
    frag = flat[start:start + width]
    if start > 0:
        frag = "…" + frag
    if start + width < len(flat):
        frag = frag + "…"
    return frag, True
