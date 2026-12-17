"""The published aggregated network must rebuild the networks of the source interactions."""

import pandas as pd
import pytest

from signed_cleavage.data.mart import COLUMNS, build_mart, is_mart, load_interactions, read_mart
from signed_cleavage.graph.builder import build_snapshots, build_topic_graphs


@pytest.fixture
def interactions():
    rows = [("b", "a", 1, "2020-06-30", "salud"), ("a", "b", -1, "2020-01-02", "salud"),
            ("a", "b", -1, "2020-07-01", "salud"), ("c", "a", -1, "2020-02-01", "no_politico"),
            ("a", "c", -1, "2020-03-01", "otro"), ("b", "c", 1, "2021-12-31", "politica")]
    df = pd.DataFrame(rows, columns=["actor_1", "actor_2", "sign", "date", "macro_topic"])
    df["date"] = pd.to_datetime(df["date"])
    return df


def _edges(graphs):
    return {k: sorted((*sorted(e[:2]), e[2]["sign"], e[2]["weight"]) for e in G.edges(data=True))
            for k, G in graphs.items()}


def test_mart_is_undirected_counts(interactions):
    m = build_mart(interactions)
    assert list(m.columns) == COLUMNS
    assert (m.actor_1 < m.actor_2).all()
    row = m[(m.actor_2 == "b") & (m.semester == "2020-H1")].iloc[0]
    assert (row.n_pos, row.n_neg) == (1, 1)


def test_round_trip_rebuilds_networks(interactions, tmp_path):
    path = tmp_path / "mart.parquet"
    build_mart(interactions).to_parquet(path, index=False)
    back = load_interactions(path, split_non_political=True)
    assert len(back) == len(interactions)
    src = interactions.rename(columns={"macro_topic": "topic"})
    assert _edges(build_snapshots(src, k_min=1)) == _edges(build_snapshots(back, k_min=1))
    assert _edges(build_topic_graphs(src, k_min=1)) == _edges(build_topic_graphs(back, k_min=1))


def test_non_political_counts_as_other_by_default(interactions, tmp_path):
    path = tmp_path / "mart.csv"
    build_mart(interactions).to_csv(path, index=False)
    assert "no_politico" not in set(load_interactions(path)["topic"])
    assert "no_politico" in set(load_interactions(path, split_non_political=True)["topic"])


def test_published_mart():
    assert is_mart(read_mart.__defaults__[0])
    m = read_mart()
    assert int((m.n_pos + m.n_neg).sum()) == 284_962
    assert m.semester.nunique() == 25
    assert not m.duplicated(COLUMNS[:4]).any()
