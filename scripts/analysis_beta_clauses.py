"""
scripts/analysis_beta_clauses.py
================================
Sensibilidad de las cláusulas de DF4 que dependen de PCD al parámetro beta.

Para beta en {0.005, 0.01, 0.05}:
  Cl1  POL_e de la bipartición semestral vs PCD sobre signos permutados
       (N_NULL réplicas por semestre; p<0,05 por semestre).
  Cl4  concordancia bloque PCD <-> bloque político (actores etiquetados izq/der,
       no neutrales, grado >= 5) vs permutación de etiquetas (1000).
  Cl2  Align_T con la partición global de la red agregada vs permutación de
       signos dentro de cada macro-tema (1000).
Cl3 no depende de beta (usa la proyección espectral).

Salida: results/analysis_beta_clauses.csv
Uso:    python scripts/analysis_beta_clauses.py [N_NULL] [N_WORKERS]
"""
from __future__ import annotations

import contextlib
import io
import sys

import numpy as np
import pandas as pd

from signed_cleavage.detectors.pcd import run_pcd
from signed_cleavage.graph.builder import (adjacency_matrix, build_signed_graph, build_snapshots,
                                 sparse_adjacency_matrix)
from signed_cleavage.metrics.alignment import topic_pair_table
from signed_cleavage.metrics.temporal import permute_signs
from signed_cleavage.parallel import run_tasks
from signed_cleavage.paths import RESULTS_DIR as RESULTS

SEED, N_PERM, MIN_N = 42, 1000, 8
BETAS = [0.005, 0.01, 0.05]
_SNAPS: dict = {}


def _kw(beta):
    return dict(alpha=1.0, beta=beta, n_restarts=10, max_iter=50, seed=SEED)


def _init() -> None:
    df = pd.read_parquet(RESULTS / "stage0_clean.parquet")
    with contextlib.redirect_stdout(io.StringIO()):
        snaps = build_snapshots(df, window="semester", sign_rule="sum", k_min=3)
    for p, G in snaps.items():
        A, nodes = sparse_adjacency_matrix(G)
        _SNAPS[p] = (A.tocsr(), nodes)


def pcd_x(A, nodes, beta):
    with contextlib.redirect_stdout(io.StringIO()):
        return np.asarray(run_pcd(A, nodes, **_kw(beta)).x, dtype=float)


def pol_e(A, x):
    C = A.tocoo()
    m = (C.row < C.col) & (x[C.row] != 0) & (x[C.col] != 0)
    s, same = C.data[m], x[C.row[m]] == x[C.col[m]]
    return float(np.mean(np.where(same, s > 0, s < 0)) * 2 - 1) if m.any() else np.nan


def task(t):
    beta, period, rep = t
    if not _SNAPS:
        _init()
    A, nodes = _SNAPS[period]
    if rep >= 0:
        A = permute_signs(A, np.random.default_rng([SEED, rep, int(period[:4]), int(period[-1])]))
    x = pcd_x(A, nodes, beta)
    out = {"beta": beta, "period": period, "rep": rep, "POL_e": pol_e(A, x)}
    if rep < 0:  # guarda la partición observada para Cl4
        deg = np.asarray((abs(A) > 0).sum(axis=1)).ravel()
        out["part"] = ";".join(f"{n}|{int(v)}" for n, v, d in zip(nodes, x, deg) if v != 0 and d >= 5)
    return out


def best_acc(x, y):
    a = float(np.mean(x == y))
    return max(a, 1.0 - a)


def main() -> None:
    n_null = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    n_workers = int(sys.argv[2]) if len(sys.argv) > 2 else None
    rng = np.random.default_rng(SEED)
    _init()
    periods = sorted(_SNAPS)
    d = run_tasks(task, [(b, p, r) for b in BETAS for p in periods for r in range(-1, n_null)],
                  RESULTS / "analysis_beta_clauses_draws.csv", n_workers=n_workers,
                  initializer=_init, resume=False)

    lab = pd.read_csv(RESULTS / "actor_coalitions.csv")
    lab = dict(zip(lab.actor, lab.bloque))
    df = pd.read_parquet(RESULTS / "stage0_clean.parquet")
    m = pd.read_csv(RESULTS / "topic_macro_mapping.csv")
    df["macro"] = df["topic"].map(dict(zip(m["topic"], m["macro_topic"]))).fillna("otro")
    with contextlib.redirect_stdout(io.StringIO()):
        G = build_signed_graph(df, sign_rule="sum", k_min=3)
        Ag, ng = adjacency_matrix(G)
    tp = df[~df["macro"].isin(["otro", "politica"])].copy()
    tp["topic"] = tp["macro"]
    pairs0 = topic_pair_table(tp, k_min=2)
    keep = pairs0.groupby("topic").size()
    pairs0 = pairs0[pairs0.topic.isin(keep[keep >= 50].index)]

    rows = []
    for b in BETAS:
        db = d[d.beta == b]
        cl1 = []
        acc_rows = []
        for p in periods:
            g = db[db.period == p]
            obs = g[g.rep == -1].iloc[0]
            nul = g[g.rep >= 0]["POL_e"].dropna().to_numpy()
            cl1.append(((np.sum(nul >= obs.POL_e) + 1) / (len(nul) + 1), obs.POL_e, nul.mean()))
            part = [s.split("|") for s in str(obs.get("part", "")).split(";") if "|" in s]
            lp = [(int(v), lab[a]) for a, v in part if lab.get(a) in ("izq", "der")]
            if len(lp) >= MIN_N and len({l for _, l in lp}) == 2:
                x = np.array([v > 0 for v, _ in lp], dtype=int)
                y = np.array([l == "izq" for _, l in lp], dtype=int)
                acc = best_acc(x, y)
                null = np.array([best_acc(x, rng.permutation(y)) for _ in range(N_PERM)])
                acc_rows.append((acc, null.mean(), (np.sum(null >= acc) + 1) / (N_PERM + 1)))
        cl1 = np.array(cl1)
        acc_rows = np.array(acc_rows)
        xg = pcd_x(Ag, ng, b)
        part = {ng[i]: xg[i] for i in range(len(ng))}
        pr = pairs0.copy()
        pr["ba"], pr["bb"] = pr["a"].map(part).fillna(0), pr["b"].map(part).fillna(0)
        pr = pr[(pr.ba != 0) & (pr.bb != 0)]
        al, aln, sig = [], [], 0
        for t, g in pr.groupby("topic"):
            s, same = g["sign"].to_numpy(), (g.ba == g.bb).to_numpy()
            a = float(np.mean(np.where(same, s > 0, s < 0)))
            nl = np.array([np.mean(np.where(same, q > 0, q < 0)) for q in (rng.permutation(s) for _ in range(N_PERM))])
            al.append(a); aln.append(nl.mean()); sig += (np.sum(nl >= a) + 1) / (N_PERM + 1) < 0.05
        rows.append({"beta": b,
                     "cl1_pole_obs": cl1[:, 1].mean(), "cl1_pole_null": cl1[:, 2].mean(),
                     "cl1_sig": int((cl1[:, 0] < 0.05).sum()), "cl1_n": len(cl1),
                     "cl4_acc": acc_rows[:, 0].mean(), "cl4_null": acc_rows[:, 1].mean(),
                     "cl4_sig": int((acc_rows[:, 2] < 0.05).sum()), "cl4_n": len(acc_rows),
                     "cl2_align": float(np.mean(al)), "cl2_null": float(np.mean(aln)),
                     "cl2_sig": int(sig), "cl2_n": len(al),
                     "n_block_mean": float(np.mean([str(v).count(";") + 1 for v in db[db.rep == -1].part]))})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "analysis_beta_clauses.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
