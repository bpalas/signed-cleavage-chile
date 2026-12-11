"""Test stratified eval/test splits."""
from pathlib import Path

import pandas as pd
import pytest

from signed_cleavage.swarm.splits import GOLD_ARTICLES, generate_splits

pytestmark = pytest.mark.skipif(
    not GOLD_ARTICLES.exists(),
    reason="requiere gold_standard_v5/ (no versionado; ver .gitignore)",
)


def test_splits_counts():
    """Verify eval and test counts."""
    splits = generate_splits(seed=42)
    # Actual data has 93 articles total, proportionally stratified
    # test_ratio = 30/93 (30.11%), eval_ratio = 63/93 (67.74%)
    assert len(splits["eval"]) == 63
    assert len(splits["test"]) == 30
    assert len(set(splits["eval"]) & set(splits["test"])) == 0  # no overlap


def test_splits_reproducible():
    """Verify deterministic with seed."""
    s1 = generate_splits(seed=42)
    s2 = generate_splits(seed=42)
    assert s1["eval"] == s2["eval"]
    assert s1["test"] == s2["test"]


def test_splits_cover_all_strata():
    """Verify test set has at least 1 article from each stratum."""
    splits = generate_splits(seed=42)
    arts = pd.read_parquet(
        Path(__file__).parent.parent.parent
        / "gold_standard_v5/data/pilot_gold_articles.parquet"
    )
    test_arts = arts[arts["article_id"].isin(splits["test"])]
    assert test_arts["stratum"].nunique() == 8
