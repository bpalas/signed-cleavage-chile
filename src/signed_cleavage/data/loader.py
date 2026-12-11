"""
data/loader.py
==============
Carga el corpus de aristas signadas.

Soporta dos formatos de entrada:

  1. Formato canónico (tesis):
       actor_1, actor_2, sign (+1/-1), topic, date, article_id

  2. Formato csc-2026 (pipeline de extracción Benjamín):
       from_node_label, to_node_label, sentiment (positive/negative/neutral),
       tema_local, publish_date, confianza (alta/media/baja), base_atribucion

La función `load_edges()` detecta el formato automáticamente y normaliza
al formato canónico. La función `load_edges_csc()` es el adaptador explícito.
"""

from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd
from pathlib import Path


# ---- Constantes ------------------------------------------------------------ #

SIGN_MAP = {
    "positive": 1, "negativo": -1, "negative": -1,
    "positivo": 1, "neutral": 0,   "neutro": 0,
    1: 1, -1: -1, 0: 0,
}

CANONICAL_COLS = {"actor_1", "actor_2", "sign", "date"}

# Columnas del pipeline csc-2026
CSC_COL_MAP = {
    "from_node_label": "actor_1",
    "to_node_label":   "actor_2",
    "sentiment":       "sign",
    "tema_local":      "topic",
    "publish_date":    "date",
}

# Niveles de confianza a incluir (descartar "baja" por defecto)
DEFAULT_CONFIANZA = {"alta", "media"}


# ---- Normalización de nombres de actor ------------------------------------- #

# Marcadores de nulo que la extracción deja como texto en lugar de un nombre
# (comparados por _name_key, es decir, sin espacios ni signos).
NULL_NAMES = {"nan", "none", "null", "na", "nat", ""}

# Marcadores que la extracción deja en lugar de un actor: «no node», «no target»,
# «sin destinatario», «desconocido», «undefined», y etiquetas con guion bajo
# («medidas_fiscales», «general_public»), que nunca son nombres propios.
_PLACEHOLDER = re.compile(
    r"^(no|sin)[ _]|^(undefined|ninguno|ninguna|nop_id)\b|desconocid|an[oó]nim|^anon_|_"
)


def _name_key(name: str) -> str:
    """
    Clave de identidad: solo las letras del nombre, en minúsculas, sin tildes,
    signos ni espacios. Así «garcía-huidobro», «garcía huidobro» y
    «Garcia Huidobro» comparten clave, igual que «delpiano» y «del piano».
    """
    s = unicodedata.normalize("NFKD", str(name))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z]", "", s.lower())


def _is_placeholder(name: str) -> bool:
    """True si el texto es un marcador de la extracción y no el nombre de un actor."""
    return bool(_PLACEHOLDER.search(str(name).strip().lower()))


def normalize_actor_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    Unifica las grafías de un mismo actor y descarta los que no son nombres.

    La extracción con LLM produce variantes de tildes del mismo nombre
    («álvaro elizalde» / «alvaro elizalde») y, en algunos casos, índices en
    lugar de nombres («0», «7»). Aquí:
      1. se descartan las interacciones con algún extremo sin letras, que
         sea un marcador de nulo en texto («nan», «none») o un marcador de la
         extracción («no node», «desconocido», etiquetas con guion bajo);
      2. las grafías con la misma clave (_name_key) se unifican en la más
         frecuente del corpus;
      3. se descartan los autolazos que aparezcan al unificar.
    """
    df = df.copy()
    for col in ("actor_1", "actor_2"):
        df[col] = df[col].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    def _is_name(s: pd.Series) -> pd.Series:
        return (s.str.contains(r"[^\W\d_]", regex=True)
                & ~s.map(_name_key).isin(NULL_NAMES)
                & ~s.map(_is_placeholder))
    df = df[_is_name(df["actor_1"]) & _is_name(df["actor_2"])]
    counts = pd.concat([df["actor_1"], df["actor_2"]]).value_counts()
    keys = counts.index.map(_name_key)
    canon = (pd.DataFrame({"name": counts.index, "n": counts.values, "key": keys})
             .sort_values(["key", "n", "name"], ascending=[True, False, True])
             .drop_duplicates("key").set_index("key")["name"])
    mapping = dict(zip(counts.index, canon.loc[keys].to_numpy()))
    df["actor_1"] = df["actor_1"].map(mapping)
    df["actor_2"] = df["actor_2"].map(mapping)
    df = df[df["actor_1"] != df["actor_2"]]
    return df.reset_index(drop=True)


def align_names_to_corpus(names: pd.Series, corpus_names) -> pd.Series:
    """
    Reescribe `names` con la grafía que usa el corpus normalizado, emparejando
    por _name_key. Los nombres sin par en el corpus quedan como estaban.
    """
    canon = {}
    for n in corpus_names:
        canon.setdefault(_name_key(n), n)
    return names.map(lambda n: canon.get(_name_key(n), n))


# ---- Funciones principales ------------------------------------------------- #

def load_edges(
    path: str | Path,
    min_date: str = None,
    max_date: str = None,
    drop_neutral: bool = True,
) -> pd.DataFrame:
    """
    Carga aristas signadas desde CSV. Detecta formato automáticamente.

    Returns
    -------
    pd.DataFrame con columnas: actor_1, actor_2, sign, topic, date, article_id
    """
    path = Path(path)
    df = pd.read_csv(path, low_memory=False)

    # Detectar formato
    if "from_node_label" in df.columns:
        df = _normalize_csc_format(df)
    else:
        df = _normalize_canonical_format(df)

    # Filtros temporales
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    if min_date:
        df = df[df["date"] >= pd.to_datetime(min_date)]
    if max_date:
        df = df[df["date"] <= pd.to_datetime(max_date)]

    # Descartar neutrales
    if drop_neutral:
        df = df[df["sign"] != 0]

    # Unificar grafías, descartar no-nombres y self-loops
    df = normalize_actor_names(df)

    df = df.reset_index(drop=True)

    _print_summary(df)
    return df


def load_edges_csc(
    path: str | Path,
    confianza: set[str] = DEFAULT_CONFIANZA,
    min_date: str = None,
    max_date: str = None,
    drop_neutral: bool = True,
) -> pd.DataFrame:
    """
    Adaptador explícito para el formato del pipeline csc-2026.

    Aplica filtro de calidad por `confianza` (alta/media/baja).
    """
    path = Path(path)
    df = pd.read_csv(path, low_memory=False)

    # Filtro de confianza antes de todo
    if "confianza" in df.columns:
        before = len(df)
        df = df[df["confianza"].isin(confianza)]
        print(f"[OK] Filtro confianza {confianza}: {before:,} -> {len(df):,} aristas")

    df = _normalize_csc_format(df)

    # Filtros temporales
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    if min_date:
        df = df[df["date"] >= pd.to_datetime(min_date)]
    if max_date:
        df = df[df["date"] <= pd.to_datetime(max_date)]

    if drop_neutral:
        df = df[df["sign"] != 0]

    df = normalize_actor_names(df)

    _print_summary(df)
    return df


# ---- Normalización --------------------------------------------------------- #

def _to_int_sign(sign: pd.Series) -> pd.Series:
    """Lleva el signo a {-1, 0, +1}; vacíos y etiquetas desconocidas quedan en 0."""
    if pd.api.types.is_string_dtype(sign) or sign.dtype == object:
        keys = sign.astype(str).str.strip().str.lower()
        numeric = pd.to_numeric(keys, errors="coerce")
        mapped = keys.map(SIGN_MAP).fillna(np.sign(numeric))
        unknown = mapped.isna() & sign.notna()
        if unknown.any():
            print(f"[WARN] {int(unknown.sum()):,} signos no reconocidos -> 0: "
                  f"{sorted(keys[unknown].unique())[:5]}")
        return mapped.fillna(0).astype(int)
    # Numérico: NaN = sin signo; un score continuo se lleva a su signo.
    return np.sign(sign.fillna(0)).astype(int)


def _normalize_csc_format(df: pd.DataFrame) -> pd.DataFrame:
    """Convierte columnas del pipeline csc-2026 al formato canónico."""
    # Renombrar solo las que existen
    rename = {k: v for k, v in CSC_COL_MAP.items() if k in df.columns}
    df = df.rename(columns=rename)

    # Mapear sentiment -> int sign
    if "sign" in df.columns:
        df["sign"] = _to_int_sign(df["sign"])

    # Columnas faltantes con defaults
    if "topic" not in df.columns:
        df["topic"] = "otro"
    if "article_id" not in df.columns:
        df["article_id"] = df.index.astype(str)

    # Normalizar nombres de actores
    for col in ("actor_1", "actor_2"):
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.lower()

    # Normalizar temas: quitar acentos básicos, lowercase
    df["topic"] = df["topic"].astype(str).str.strip().str.lower()

    return df[["actor_1", "actor_2", "sign", "topic", "date", "article_id"]].copy()


def _normalize_canonical_format(df: pd.DataFrame) -> pd.DataFrame:
    """Valida y normaliza el formato canónico."""
    missing = CANONICAL_COLS - set(df.columns)
    if missing:
        raise ValueError(f"Columnas faltantes: {missing}")

    # Mapear sign si es texto
    df["sign"] = _to_int_sign(df["sign"])

    if "topic" not in df.columns:
        df["topic"] = "otro"
    if "article_id" not in df.columns:
        df["article_id"] = df.index.astype(str)

    for col in ("actor_1", "actor_2"):
        df[col] = df[col].astype(str).str.strip().str.lower()

    df["topic"] = df["topic"].astype(str).str.strip().str.lower()

    return df[["actor_1", "actor_2", "sign", "topic", "date", "article_id"]].copy()


# ---- Utilidades ------------------------------------------------------------ #

def _print_summary(df: pd.DataFrame) -> None:
    n_pos = (df["sign"] == 1).sum()
    n_neg = (df["sign"] == -1).sum()
    actors = pd.concat([df["actor_1"], df["actor_2"]]).nunique()
    print(f"[OK] {len(df):,} aristas · "
          f"+ {n_pos:,} ({n_pos/len(df):.0%}) · "
          f"- {n_neg:,} ({n_neg/len(df):.0%}) · "
          f"{actors:,} actores · "
          f"{df['date'].min().date()} -> {df['date'].max().date()}")


def summary(df: pd.DataFrame) -> None:
    """Imprime estadísticas descriptivas del corpus."""
    print("\n=== Resumen del corpus ===")
    print(f"  Aristas totales   : {len(df):,}")
    print(f"  Positivas         : {(df['sign']==1).sum():,} ({(df['sign']==1).mean():.1%})")
    print(f"  Negativas         : {(df['sign']==-1).sum():,} ({(df['sign']==-1).mean():.1%})")
    print(f"  Actores únicos    : {pd.concat([df['actor_1'], df['actor_2']]).nunique():,}")
    if "topic" in df.columns:
        print(f"  Top temas         : {df['topic'].value_counts().head(5).to_dict()}")
    print(f"  Rango temporal    : {df['date'].min().date()} -> {df['date'].max().date()}")
