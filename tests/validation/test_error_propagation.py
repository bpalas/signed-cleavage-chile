from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from signed_cleavage.validation import error_propagation as ep


def _df(n=1000):
    rng = np.random.default_rng(0)
    a1 = rng.choice(["r1", "r2", "x1", "x2"], n)
    a2 = rng.choice(["r3", "r4", "x3"], n)
    return pd.DataFrame({"actor_1": a1, "actor_2": a2,
                         "sign": rng.choice([-1, 1], n),
                         "date": pd.Timestamp("2020-03-01")})


def test_semester_como_build_snapshots():
    s = ep.semester(pd.Series(pd.to_datetime(["2019-06-30", "2019-07-01"])))
    assert list(s) == ["2019-H1", "2019-H2"]


def test_roster_count():
    df = _df(10)
    n = ep.roster_count(df, {"r1", "r2", "r3", "r4"})
    exp = df["actor_1"].str.startswith("r").astype(int) + df["actor_2"].str.startswith("r").astype(int)
    assert (n == exp.to_numpy()).all()


@pytest.mark.parametrize("mode", ["uniform", "off_roster"])
def test_flip_invierte_exactamente_eps_n(mode):
    df = _df()
    n_r = ep.roster_count(df, {"r1", "r2", "r3", "r4"})
    s = df["sign"].to_numpy()
    out = ep.flip_signs(s, n_r, 0.1, mode, np.random.default_rng(1))
    changed = out != s
    assert changed.sum() == 100
    if mode == "off_roster":
        assert (n_r[changed] < 2).all()


def test_flip_off_roster_satura_si_no_alcanzan():
    s = np.ones(10, dtype=int)
    n_r = np.array([2] * 8 + [1, 0])
    out = ep.flip_signs(s, n_r, 0.5, "off_roster", np.random.default_rng(0))
    assert (out == -1).sum() == 2 and (out[8:] == -1).all()


def test_flip_eps_cero_no_cambia_nada():
    s = np.array([1, -1, 1])
    assert (ep.flip_signs(s, np.zeros(3), 0.0, "uniform", np.random.default_rng(0)) == s).all()


def test_thin_respeta_el_recall_por_tipo():
    n_r = np.repeat([2, 1, 0], 20000)
    keep = ep.thin_mask(n_r, np.random.default_rng(0))
    for k, r in ep.RECALL_BY_ROSTER.items():
        assert keep[n_r == k].mean() == pytest.approx(r, abs=0.02)


def test_perturb_es_reproducible_con_la_misma_semilla():
    df = _df()
    n_r = ep.roster_count(df, {"r1", "r2", "r3", "r4"})
    a = ep.perturb(df, n_r, 0.065, "uniform", True, np.random.default_rng([42, 1, 0]))
    b = ep.perturb(df, n_r, 0.065, "uniform", True, np.random.default_rng([42, 1, 0]))
    pd.testing.assert_frame_equal(a, b)
    assert len(a) < len(df)


def test_cl4_concordancia_perfecta_y_minimo_n(monkeypatch):
    # dos bloques de 5 actores, positivos dentro y negativos entre bloques
    nodes = [f"a{i}" for i in range(10)]
    x = np.array([1] * 5 + [-1] * 5, dtype=float)
    A = np.outer(x, x)
    np.fill_diagonal(A, 0)
    A = csr_matrix(A)
    lab = pd.DataFrame({"actor": nodes, "bloque": ["izq"] * 5 + ["der"] * 5})
    acc, acc_null, p, n = ep.cl4_concordance(A, nodes, x, lab, np.random.default_rng(0))
    assert n == 10 and acc == 1.0 and acc_null < 1.0 and p < 0.05
    acc, _, _, n = ep.cl4_concordance(A, nodes, x, lab.iloc[:6], np.random.default_rng(0))
    assert n == 6 and np.isnan(acc)          # n < 8: no se evalúa
