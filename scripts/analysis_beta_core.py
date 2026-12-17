"""
scripts/analysis_beta_core.py
=============================
Sensibilidad del NÚCLEO ORGANIZADOR al parámetro beta de PCD.

sensitivity.py solo reporta promedios agregados (POL,
BAL, |V_S|); aquí se re-corre PCD con beta en {0.005, 0.01, 0.05} sobre los
mismos 25 snapshots del pipeline (data/mart/signed_network.parquet, sign_rule="sum",
k_min=3, alpha=1, 10 reinicios, seed=42) y, para cada beta y periodo:

  - |V_S|, POL y BAL (compute_aronsson_metrics) y NMI con EigenSign;
  - núcleo = cuadrante nucleo_organizador del plano (plane_roles, deg >= 5,
    actores basura excluidos solo del plano);
  - frustración del núcleo frente a 1000 conjuntos estratificados por decil
    de grado (como analysis_core_validation_temporal.py);
  - Jaccard del núcleo con el de beta = 0.01 y fracción de los organizadores
    comunes asignados al mismo lado;
  - concordancia con los bloques políticos (Cl4, mejor de las dos
    asignaciones) entre actores etiquetados elegibles.

Con beta = 0.01 debe reproducir core_plane_temporal.csv (chequeo impreso).

Salidas: results/analysis_beta_core.csv (beta x periodo)
         results/analysis_beta_core_persistence.csv (organizador en >= 5 semestres)
Uso:     set PYTHONIOENCODING=utf-8 && python scripts/analysis_beta_core.py
"""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pandas as pd

from signed_cleavage.data.mart import load_interactions
from signed_cleavage.core.plane import induced_subgraph_stats, plane_roles
from signed_cleavage.detectors.pcd import run_eigensign, run_pcd
from signed_cleavage.graph.builder import build_snapshots, sparse_adjacency_matrix
from signed_cleavage.metrics.nulls import degree_stratified_sample
from signed_cleavage.metrics.structural import compare_partitions, compute_aronsson_metrics
from signed_cleavage.paths import RESULTS_DIR as RESULTS

BETAS = [0.005, 0.01, 0.05]
BASE = 0.01
SEED, N_NULL, MIN_DEG = 42, 1000, 5
JUNK = {"0", "nan", ""}


def best_acc(x: np.ndarray, y: np.ndarray) -> float:
    a = float(np.mean(x == y))
    return max(a, 1 - a)


def main() -> None:
    df = load_interactions()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    with contextlib.redirect_stdout(io.StringIO()):
        snaps = build_snapshots(df, window="semester", sign_rule="sum", k_min=3)
    lab = pd.read_csv(RESULTS / "actor_coalitions.csv")
    lab = lab[lab["bloque"].isin(["izq", "der"])].set_index("actor")["bloque"]
    ref = pd.read_csv(RESULTS / "core_plane_temporal.csv")

    cores: dict[tuple[float, str], dict[str, int]] = {}
    rows = []
    for beta in BETAS:
        rng = np.random.default_rng(SEED)
        for p in sorted(snaps):
            G = snaps[p]
            if G.number_of_nodes() < 5 or G.number_of_edges() < 5:
                continue
            A, nodes = sparse_adjacency_matrix(G)
            A = A.tocsr()
            res = run_pcd(A, nodes, alpha=1.0, beta=beta, n_restarts=10,
                          max_iter=50, seed=SEED)
            x = np.asarray(res.x, dtype=float)
            m = compute_aronsson_metrics(res.x, A, alpha=1.0)
            nmi = compare_partitions(res.x, run_eigensign(A, nodes, seed=SEED).x)["NMI"]

            d = plane_roles(A, nodes, x, min_deg=MIN_DEG, exclude=JUNK)
            core_df = d[d["rol_plano"] == "nucleo_organizador"]
            core = dict(zip(core_df["actor"], core_df["block"]))
            cores[(beta, p)] = core
            idx = {n: i for i, n in enumerate(nodes)}

            row = {"beta": beta, "period": p, "n_VS": int((x != 0).sum()),
                   "POL": m["POL"], "BAL": m["BAL"], "NMI_eigensign": nmi,
                   "n_eligible": len(d), "core_n": len(core)}

            if len(core) >= 3 and len(d) >= 10:
                pool = d.set_index("actor")["degree"]
                c = induced_subgraph_stats(A, [idx[n] for n in core], x)
                nf = np.array([induced_subgraph_stats(
                    A, [idx[n] for n in degree_stratified_sample(pool, list(core), rng)], x)["frust"]
                    for _ in range(N_NULL)])
                row.update(frust_core=c["frust"], frust_null=float(np.nanmean(nf)),
                           p_frust=np.nan if np.isnan(c["frust"])
                           else (np.sum(nf <= c["frust"]) + 1) / (N_NULL + 1))

            g = d[d["actor"].isin(lab.index)]
            if len(g) >= 8 and lab.loc[g["actor"]].nunique() == 2:
                row["cl4_acc"] = best_acc((g["block"] > 0).to_numpy().astype(int),
                                          (lab.loc[g["actor"]] == "izq").to_numpy().astype(int))
            rows.append(row)
            print(f"beta={beta} {p}: |V_S|={row['n_VS']:3d} núcleo={len(core):2d} "
                  f"frust {row.get('frust_core', np.nan):.2f} vs {row.get('frust_null', np.nan):.2f}",
                  flush=True)

    out = pd.DataFrame(rows)
    # Jaccard y lado frente al núcleo base
    jac, side = [], []
    for _, r in out.iterrows():
        a, b = cores[(r["beta"], r["period"])], cores.get((BASE, r["period"]), {})
        inter = set(a) & set(b)
        uni = set(a) | set(b)
        jac.append(len(inter) / len(uni) if uni else np.nan)
        if inter:
            s = np.mean([a[n] == b[n] for n in inter])
            side.append(max(s, 1 - s))
        else:
            side.append(np.nan)
    out["jaccard_vs_base"] = jac
    out["side_vs_base"] = side
    out.round(4).to_csv(RESULTS / "analysis_beta_core.csv", index=False)

    # chequeo: beta base reproduce el núcleo del pipeline
    same = []
    for p in out.loc[out["beta"] == BASE, "period"]:
        r = set(ref.loc[(ref["period"] == p) & (ref["rol_plano"] == "nucleo_organizador"), "actor"])
        same.append(r == set(cores[(BASE, p)]))
    print(f"\nbeta base reproduce core_plane_temporal en {sum(same)}/{len(same)} periodos")

    # persistencia de organizadores por beta
    pers = []
    for beta in BETAS:
        cnt = pd.Series([a for (b, _), c in cores.items() if b == beta for a in c]).value_counts()
        for a, n in cnt[cnt >= 5].items():
            pers.append({"beta": beta, "actor": a, "n_semestres_organizador": int(n)})
    pd.DataFrame(pers).to_csv(RESULTS / "analysis_beta_core_persistence.csv", index=False)

    s = out.groupby("beta").agg(
        n_VS=("n_VS", "mean"), POL=("POL", "mean"), BAL=("BAL", "mean"),
        NMI=("NMI_eigensign", "mean"), core_n=("core_n", "mean"),
        frust_core=("frust_core", "mean"), frust_null=("frust_null", "mean"),
        sig_frust=("p_frust", lambda v: int((v < 0.05).sum())),
        periods=("period", "count"),
        jaccard=("jaccard_vs_base", "mean"), side=("side_vs_base", "mean"),
        cl4=("cl4_acc", "mean"))
    print("\n" + s.round(3).to_string())
    print(f"-> {RESULTS / 'analysis_beta_core.csv'}")


if __name__ == "__main__":
    main()
