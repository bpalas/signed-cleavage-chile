import pandas as pd
import pytest

from signed_cleavage.data.loader import load_edges, load_edges_csc


@pytest.fixture
def csc_csv(tmp_path):
    path = tmp_path / "edges_csc.csv"
    pd.DataFrame({
        "publish_date":    ["2019-06-21", "2019-05-29", "2019-05-30"],
        "from_node_label": ["A", "B", "C"],
        "to_node_label":   ["B", "C", "A"],
        "sentiment":       ["negative", "Positive", "neutral"],
        "tema_local":      ["t1", "t2", "t3"],
        "confianza":       ["alta", "alta", "media"],
    }).to_csv(path, index=False)
    return path


@pytest.fixture
def canonical_csv(tmp_path):
    path = tmp_path / "edges_canonical.csv"
    pd.DataFrame({
        "actor_1": ["a", "b", "c"],
        "actor_2": ["b", "c", "a"],
        "sign":    ["negativo", "positivo", "neutro"],
        "date":    ["2019-06-21", "2019-05-29", "2019-05-30"],
    }).to_csv(path, index=False)
    return path


@pytest.mark.parametrize("loader", [load_edges, load_edges_csc])
def test_csc_sentiment_text_maps_to_int_sign(csc_csv, loader):
    df = loader(csc_csv)
    assert pd.api.types.is_integer_dtype(df["sign"])
    assert sorted(df["sign"].tolist()) == [-1, 1]


def test_canonical_sign_text_maps_to_int_sign(canonical_csv):
    df = load_edges(canonical_csv)
    assert pd.api.types.is_integer_dtype(df["sign"])
    assert sorted(df["sign"].tolist()) == [-1, 1]


def _canonical(tmp_path, sign):
    path = tmp_path / "edges.csv"
    pd.DataFrame({
        "actor_1": ["a", "b", "c", "d"],
        "actor_2": ["b", "c", "d", "a"],
        "sign":    sign,
        "date":    ["2019-06-21"] * 4,
    }).to_csv(path, index=False)
    return path


@pytest.mark.parametrize("sign, expected", [
    ([1, -1, 0, 1], [-1, 1, 1]),                         # enteros
    ([1.0, -1.0, None, 1.0], [-1, 1, 1]),                # float con vacío
    ([0.7, -0.4, 0.0, 0.9], [-1, 1, 1]),                 # score continuo -> signo
    ([" Negative ", "1", "-1", "raro"], [-1, -1, 1]),    # espacios, números en texto, desconocido
])
def test_sign_variants_map_to_int(tmp_path, sign, expected):
    df = load_edges(_canonical(tmp_path, sign))
    assert pd.api.types.is_integer_dtype(df["sign"])
    assert sorted(df["sign"].tolist()) == expected
