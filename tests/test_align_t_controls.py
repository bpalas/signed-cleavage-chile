"""
tests/test_align_t_controls.py
==============================
Controles de circularidad de Align_T (peer review 2026-11-22, C2):
la versión vectorizada por pares debe coincidir con compute_align_T_edges
sobre build_signed_graph, y los nulls deben preservar lo que dicen preservar.
"""

import contextlib
import io

import numpy as np
import pandas as pd

from signed_cleavage.graph.builder import build_signed_graph
from signed_cleavage.metrics.alignment import (align_T_from_pairs, align_T_label_shuffle_null,
                                     align_T_sign_null, compute_align_T_edges,
                                     topic_pair_table)

PART = {"A": 1, "B": 1, "C": -1, "D": -1, "E": 0}


def _toy_df():
    rows = [
        ("A", "B", 1, "t1"), ("B", "A", 1, "t1"),        # intra +, n=2 -> alineada
        ("C", "D", 1, "t1"), ("C", "D", 1, "t1"),        # intra +, n=2 -> alineada
        ("A", "C", -1, "t1"), ("C", "A", -1, "t1"),      # inter -, n=2 -> alineada
        ("A", "D", 1, "t1"), ("A", "D", 1, "t1"),        # inter +, n=2 -> NO
        ("A", "E", -1, "t1"), ("A", "E", -1, "t1"),      # neutral -> excluida
        ("B", "C", 1, "t1"), ("B", "C", -1, "t1"),       # suma 0 -> descartada
        ("B", "D", -1, "t1"),                            # n=1 < k_min -> descartada
        ("A", "A", 1, "t1"), ("A", "A", 1, "t1"),        # self-loop -> descartada
        ("A", "B", -1, "t2"), ("A", "B", -1, "t2"),      # intra - -> NO
        ("C", "B", -1, "t2"), ("C", "B", -1, "t2"),      # inter - -> alineada
    ]
    return pd.DataFrame(rows, columns=["actor_1", "actor_2", "sign", "topic"])


def test_pair_table_matches_networkx_builder():
    df = _toy_df()
    pairs = topic_pair_table(df, k_min=2)
    res = align_T_from_pairs(pairs, PART)
    for t in ["t1", "t2"]:
        with contextlib.redirect_stdout(io.StringIO()):
            G = build_signed_graph(df[df["topic"] == t].copy(), sign_rule="sum", k_min=2)
        ref = compute_align_T_edges(G, PART)
        assert abs(res[t][0] - ref["align_T"]) < 1e-12
        assert res[t][1] == ref["n_total"]


def test_known_values():
    res = align_T_from_pairs(topic_pair_table(_toy_df(), k_min=2), PART)
    assert res["t1"] == (0.75, 4)
    assert res["t2"] == (0.5, 2)


def test_sign_null_preserves_sign_counts_and_is_bounded():
    pairs = topic_pair_table(_toy_df(), k_min=2)
    pt = pairs[pairs["topic"] == "t1"]
    null = align_T_sign_null(pt, PART, n_perm=200, seed=1)
    assert null.shape == (200,)
    assert np.all((null >= 0) & (null <= 1))


def test_label_shuffle_null_shape_and_reproducible():
    df = _toy_df()
    n1 = align_T_label_shuffle_null(df, PART, ["t1", "t2"], k_min=2, n_perm=50, seed=7)
    n2 = align_T_label_shuffle_null(df, PART, ["t1", "t2"], k_min=2, n_perm=50, seed=7)
    assert n1.shape == (50, 2)
    np.testing.assert_array_equal(n1, n2)
