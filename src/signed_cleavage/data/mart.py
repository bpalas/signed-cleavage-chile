"""
data/mart.py
============
Published data layer: the aggregated signed network.

One row per (actor pair, semester, macro-topic) with the number of positive and
negative interactions. It holds no article text, article dates, article ids or
free-text topics. Every analysis in the thesis works on counts per pair,
semester and macro-topic, so `load_interactions` rebuilds an equivalent
interaction table from it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from signed_cleavage.paths import MART

KEYS = ["actor_1", "actor_2", "semester", "macro_topic"]
COLUMNS = [*KEYS, "n_pos", "n_neg"]
NON_POLITICAL = "no_politico"


def build_mart(interactions: pd.DataFrame) -> pd.DataFrame:
    """Aggregate interactions (actor_1, actor_2, sign, date, macro_topic) to the mart."""
    d = interactions
    swap = (d["actor_1"] > d["actor_2"]).to_numpy()
    date = pd.to_datetime(d["date"])
    out = pd.DataFrame({
        "actor_1": np.where(swap, d["actor_2"], d["actor_1"]),
        "actor_2": np.where(swap, d["actor_1"], d["actor_2"]),
        "semester": date.dt.year.astype(str).to_numpy()
                    + np.where(date.dt.month <= 6, "-H1", "-H2"),
        "macro_topic": d["macro_topic"].to_numpy(),
        "n_pos": (d["sign"] > 0).astype("int32").to_numpy(),
        "n_neg": (d["sign"] < 0).astype("int32").to_numpy(),
    })
    return out.groupby(KEYS, as_index=False)[["n_pos", "n_neg"]].sum()


def read_mart(path: str | Path = MART) -> pd.DataFrame:
    path = Path(path)
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{path} is not an aggregated network; missing columns: {sorted(missing)}")
    return df[COLUMNS]


def is_mart(path: str | Path) -> bool:
    """True if the file is an aggregated network rather than a raw edge list."""
    path = Path(path)
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        cols = pq.read_schema(path).names
    else:
        cols = pd.read_csv(path, nrows=0).columns
    return set(COLUMNS) <= set(cols)


def load_interactions(path: str | Path = MART, split_non_political: bool = False) -> pd.DataFrame:
    """
    Expand the mart to one row per interaction.

    Columns: actor_1, actor_2, sign, topic, macro, date. `topic` and `macro` both
    hold the macro-topic. `date` is a nominal date inside the semester, not the
    article date. Non-political interactions count as "otro" unless
    `split_non_political` is set.
    """
    m = read_mart(path)
    parts = [m.loc[m.index.repeat(m[col]), KEYS].assign(sign=sign)
             for col, sign in (("n_pos", 1), ("n_neg", -1))]
    df = pd.concat(parts).sort_index(kind="stable").reset_index(drop=True)
    macro = df["macro_topic"]
    if not split_non_political:
        macro = macro.replace(NON_POLITICAL, "otro")
    month_day = np.where(df["semester"].str.endswith("H1"), "-03-31", "-09-30")
    return pd.DataFrame({
        "actor_1": df["actor_1"], "actor_2": df["actor_2"], "sign": df["sign"].astype("int64"),
        "topic": macro, "macro": macro,
        "date": pd.to_datetime(df["semester"].str[:4] + month_day),
    })
