"""
tests/test_revision_1210.py
===========================
Funciones agregadas en la revisión 2026-12-10: línea divisoria (persistencia,
negativas por bloque), bootstrap y diagnóstico de entidades.
"""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from signed_cleavage.data.entities import ambiguity_table, long_variants, mention_counts
from signed_cleavage.metrics.bootstrap import paired_mean_ci, within_unit_ci
from signed_cleavage.metrics.dividing_line import (classify_signs, formal_line, line_transition,
                                         negative_ties_by_bloc, node_table,
                                         sign_test_greater)


def _sym(n, edges):
    A = np.zeros((n, n))
    for i, j, s in edges:
        A[i, j] = A[j, i] = s
    return csr_matrix(A)


def test_classify_signs():
    assert classify_signs(1.0, 1.0, 2, 2) == "puente"
    assert classify_signs(0.0, 0.0, 2, 2) == "blanco_comun"
    assert classify_signs(1.0, 0.0, 2, 2) == "cruzado_equilibrado"
    assert classify_signs(1.0, np.nan, 2, 0) == "un_bloque"


def test_node_table_matches_formal_line():
    # 0,1 bloque A; 2,3 bloque B; 4 neutral atacado por ambos lados
    A = _sym(5, [(0, 1, 1), (2, 3, 1), (0, 2, -1), (4, 0, -1), (4, 2, -1), (4, 1, -1)])
    x = np.array([1, 1, -1, -1, 0])
    nodes = list("abcde")
    t = node_table(A, nodes, x, "p", beta=0.01)
    _, rows = formal_line(A, nodes, x, "p", beta=0.01)
    assert set(t[t.in_line].actor) == {r["actor"] for r in rows} == {"e"}
    assert rows[0]["tipo"] == "blanco_comun" and t.set_index("actor").loc["e", "g"] == 3


def test_line_transition_and_sign_test():
    prev = pd.DataFrame({"actor": list("abcdef"), "g": [3, 3, 3, 3, 3, 3],
                         "deg": [3] * 6, "block": [0, 0, 1, 1, -1, -1],
                         "tau": 1.0, "in_line": [True, True, False, False, False, False]})
    nxt = pd.DataFrame({"actor": list("abcdef"),
                        "in_line": [True, False, True, False, False, False]})
    r = line_transition(prev, nxt, by="g", bins=(1, 3, 6, 10))
    assert r["obs"] == 0.5 and r["base_strat"] == 0.25 and r["n_dropped"] == 0
    st = sign_test_greater([0.5] * 10, [0.2] * 10)
    assert st["n_pos"] == 10 and st["p"] < 0.001


def test_negative_ties_by_bloc():
    A = _sym(4, [(0, 1, -1), (0, 2, -1), (0, 3, 1)])
    x = np.array([0, 1, -1, 1])
    lab = {"a": "der", "b": "der", "c": "izq", "d": "izq"}
    r = negative_ties_by_bloc(A, list("abcd"), x, 0, lab)
    assert (r["neg_assigned"], r["neg_own"], r["neg_other"]) == (2, 1, 1)
    assert (r["neg_to_der"], r["neg_to_izq"]) == (1, 1)


def test_bootstrap_ci_contains_mean_and_is_reproducible():
    obs = np.linspace(0.6, 0.8, 25)
    r1 = paired_mean_ci(obs, obs - 0.1, n_boot=2000, seed=42)
    r2 = paired_mean_ci(obs, obs - 0.1, n_boot=2000, seed=42)
    assert r1 == r2
    assert r1["obs_lo"] <= r1["obs_mean"] <= r1["obs_hi"]
    assert np.isclose(r1["diff_lo"], 0.1) and np.isclose(r1["diff_hi"], 0.1)
    w = within_unit_ci([np.ones(5), np.zeros(5)], np.mean, n_boot=200, seed=1)
    assert w["obs_mean"] == 0.5 and w["obs_lo"] == w["obs_hi"] == 0.5


def test_entity_ambiguity_table():
    df = pd.DataFrame({"actor_1": ["ricardo lagos"] * 6 + ["ricardo lagos weber"] * 5
                       + ["presidente"] * 5,
                       "actor_2": ["x"] * 16,
                       "date": pd.to_datetime(["2020-01-01"] * 16)})
    c = mention_counts(df)
    assert list(long_variants("ricardo lagos", c)) == [5]
    t = ambiguity_table(df, top=4, roles={"presidente"},
                        known_homonyms={"ricardo lagos": "nota"}).set_index("actor")
    assert t.loc["ricardo lagos", "ambiguedad"] == "homonimo_conocido"
    assert t.loc["presidente", "tipo_nodo"] == "rol"
