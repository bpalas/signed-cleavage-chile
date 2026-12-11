import pandas as pd

from signed_cleavage.data.loader import align_names_to_corpus, normalize_actor_names


def test_null_markers_and_digits_are_dropped():
    df = pd.DataFrame({
        "actor_1": ["ana", "nan", "None", "7", "ana"],
        "actor_2": ["luis", "luis", "ana", "luis", "NULL"],
        "sign": [1, -1, 1, -1, 1],
    })
    out = normalize_actor_names(df)
    assert out[["actor_1", "actor_2"]].values.tolist() == [["ana", "luis"]]


def test_align_names_uses_corpus_spelling():
    labels = pd.Series(["fuad chahin", "otro actor"])
    out = align_names_to_corpus(labels, ["fuad chahín", "ana"])
    assert out.tolist() == ["fuad chahín", "otro actor"]
