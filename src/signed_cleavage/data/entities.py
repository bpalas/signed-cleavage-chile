"""
data/entities.py
================
Diagnóstico de entidades del corpus (revisión 2026-12-10, PR-05-entidades):
nombres cortos que conviven con variantes largas (posibles homónimos, p. ej.
«ricardo lagos» frente a «ricardo lagos weber» / «ricardo lagos escobar») y
nodos que son cargos o marcadores en lugar de personas.

No fusiona ni renombra nada: solo describe. Las listas de roles se pasan desde
el script que llama (sets explícitos).
"""

from __future__ import annotations

import pandas as pd


def mention_counts(df: pd.DataFrame) -> pd.Series:
    """Menciones por nombre (actor_1 + actor_2), orden descendente."""
    return pd.concat([df["actor_1"], df["actor_2"]]).value_counts()


def mention_years(df: pd.DataFrame) -> pd.DataFrame:
    """Primer y último año de mención por nombre."""
    yr = pd.to_datetime(df["date"], errors="coerce").dt.year
    long = pd.DataFrame({"actor": pd.concat([df["actor_1"], df["actor_2"]]).to_numpy(),
                         "year": pd.concat([yr, yr]).to_numpy()}).dropna()
    return long.groupby("actor")["year"].agg(first_year="min", last_year="max").astype(int)


def long_variants(name: str, counts: pd.Series, min_mentions: int = 5) -> pd.Series:
    """Nombres que extienden `name` con más tokens («name ...»), con >= min_mentions."""
    pref = name + " "
    idx = [n for n in counts.index if isinstance(n, str) and n.startswith(pref)]
    v = counts.loc[idx]
    return v[v >= min_mentions].sort_values(ascending=False)


def ambiguity_table(df: pd.DataFrame, top: int = 400, roles: set = frozenset(),
                    collective: set = frozenset(), known_homonyms: dict | None = None,
                    min_variant_mentions: int = 5) -> pd.DataFrame:
    """
    Tabla de los `top` nombres más mencionados con:
      tipo_nodo        rol | colectivo_gobierno | nombre
      n_variantes_largas / variantes_largas  («nombre apellido2», con menciones y años)
      ambiguedad       homonimo_conocido | variantes_multiples | variante_unica | ""
    """
    known_homonyms = known_homonyms or {}
    counts = mention_counts(df)
    years = mention_years(df)
    rows = []
    for name, n in counts.head(top).items():
        lv = long_variants(name, counts, min_variant_mentions)
        desc = "; ".join(f"{v} ({c}; {years.loc[v, 'first_year']}-{years.loc[v, 'last_year']})"
                         for v, c in lv.items())
        if name in known_homonyms:
            amb = "homonimo_conocido"
        elif len(lv) >= 2:
            amb = "variantes_multiples"
        elif len(lv) == 1:
            amb = "variante_unica"
        else:
            amb = ""
        rows.append({"actor": name, "mentions": int(n),
                     "first_year": years.loc[name, "first_year"],
                     "last_year": years.loc[name, "last_year"],
                     "tipo_nodo": ("rol" if name in roles else
                                   "colectivo_gobierno" if name in collective else "nombre"),
                     "n_variantes_largas": len(lv),
                     "menciones_variantes_largas": int(lv.sum()),
                     "variantes_largas": desc, "ambiguedad": amb,
                     "nota": known_homonyms.get(name, "")})
    return pd.DataFrame(rows)
