from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from signed_cleavage.paths import GOLD_V5_DATA

GOLD_DIR = GOLD_V5_DATA


def load_unions_by_article(gold_dir: Path = GOLD_DIR) -> dict:
    out = {}
    for f in (gold_dir / "pilot_entity_unions").glob("*.yaml"):
        doc = yaml.safe_load(f.read_text(encoding="utf-8"))
        aid = doc["article_id"]
        out[aid] = {
            u["union_id"]: {"type": u.get("type"),
                            "canonical_names": u.get("canonical_names") or [],
                            "surfaces": u.get("surfaces") or []}
            for u in doc.get("entities_union", [])
        }
    return out


def load_gold_relations(pilot: int = 1, gold_dir: Path = GOLD_DIR) -> pd.DataFrame:
    name = "pilot_gold_final.parquet" if pilot == 1 else "pilot2_gold_final.parquet"
    return pd.read_parquet(gold_dir / name)


def load_articles(gold_dir: Path = GOLD_DIR) -> pd.DataFrame:
    return pd.read_parquet(gold_dir / "pilot_gold_articles.parquet")


def gold_by_article(pilot: int = 1, gold_dir: Path = GOLD_DIR) -> dict:
    df = load_gold_relations(pilot, gold_dir)
    out: dict = {}
    for _, r in df.iterrows():
        out.setdefault(r["article_id"], []).append(
            {"u_from": r["u_from"], "u_to": r["u_to"], "polarity": r["polarity"]}
        )
    return out
