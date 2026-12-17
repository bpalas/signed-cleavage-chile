"""
scripts/build_mart.py
=====================
Build the published aggregated network from the non-distributed interaction
table (stage 0 output) and the raw-topic mapping. Only needed to regenerate the
mart from the source corpus; the analyses start from the mart.

Usage:
    python scripts/build_mart.py --interactions stage0_clean.parquet \
                                 --topic-mapping topic_macro_mapping.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from signed_cleavage.data.mart import NON_POLITICAL, build_mart
from signed_cleavage.paths import MART

# Keywords for sport, culture and entertainment, searched in the raw topic.
NONPOL = r"deport|f[úu]tbol|tenis|olimp|cultur|m[úu]sic|cine|teatro|arte|farándul|farandul|espect[áa]cul|televis|festival|literat"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--interactions", required=True)
    ap.add_argument("--topic-mapping", required=True)
    ap.add_argument("--out", default=str(MART))
    args = ap.parse_args()

    df = pd.read_parquet(args.interactions)
    m = pd.read_csv(args.topic_mapping)
    df["macro_topic"] = df["topic"].map(dict(zip(m["topic"], m["macro_topic"]))).fillna("otro")
    nonpol = df["topic"].str.lower().str.contains(NONPOL, regex=True, na=False)
    df.loc[nonpol & (df["macro_topic"] == "otro"), "macro_topic"] = NON_POLITICAL

    mart = build_mart(df)
    total = int(mart["n_pos"].sum() + mart["n_neg"].sum())
    if total != len(df):
        raise SystemExit(f"mart holds {total:,} interactions, input has {len(df):,}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    mart.to_parquet(out, index=False)
    print(f"{out}: {len(mart):,} rows, {total:,} interactions")


if __name__ == "__main__":
    main()
