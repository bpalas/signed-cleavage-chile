"""Stratified eval/test splits from pilot_gold_articles.parquet."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from signed_cleavage.paths import GOLD_V5_DATA, SWARM_RESULTS

GOLD_ARTICLES = GOLD_V5_DATA / "pilot_gold_articles.parquet"
SPLITS_PATH = SWARM_RESULTS / "splits.json"


def generate_splits(seed: int = 42) -> dict:
    """
    Generate stratified eval/test split.

    Proportionally allocates test articles per stratum at ~30% ratio (30/93).
    Ensures each stratum has at least 1 article in test set.

    Args:
        seed: Random seed for reproducibility.

    Returns:
        Dict with "eval" (list of article_id), "test" (list of article_id), and "seed".
    """
    arts = pd.read_parquet(GOLD_ARTICLES)
    rng = np.random.default_rng(seed)

    eval_ids: list[str] = []
    test_ids: list[str] = []

    for _, group in arts.groupby("stratum", sort=False):
        ids = group["article_id"].tolist()
        ids_arr = np.array(ids)
        rng.shuffle(ids_arr)
        ids = ids_arr.tolist()

        # Allocate ~30% to test, at least 1
        n_test = max(1, round(len(ids) * 30 / 93))
        test_ids.extend(ids[:n_test])
        eval_ids.extend(ids[n_test:])

    return {"eval": eval_ids, "test": test_ids, "seed": seed}


def load_splits(seed: int = 42) -> dict:
    """
    Load splits from disk, or generate and persist if missing.

    Args:
        seed: Random seed (only used if generating).

    Returns:
        Dict with "eval", "test", and "seed".
    """
    if SPLITS_PATH.exists():
        return json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    splits = generate_splits(seed=seed)
    SPLITS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SPLITS_PATH.write_text(json.dumps(splits, indent=2), encoding="utf-8")
    return splits
