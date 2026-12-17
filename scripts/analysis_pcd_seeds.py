"""
scripts/analysis_pcd_seeds.py
=============================
Estabilidad de la partición PCD frente a la semilla (revisión 2026-12-10,
PR-03-pcd-semillas).

PCD es una búsqueda local con reinicios aleatorios: con otra semilla puede
devolver otro óptimo local. La revisión encontró que, con los 10 reinicios
preregistrados, el lado de los actores asignados coincide entre semillas pero
no quién queda neutral. Aquí se mide eso y su efecto sobre las cifras que
dependen de la partición.

Por semestre y configuración, PCD con N_SEEDS semillas (42, 43, ...):

    configuración  reinicios aleatorios  reinicio extra en sgn(v1)
    r10            10 (preregistrado)    no   <- análisis principal (semilla 42)
    r10_v1         10                    sí
    r100           100                   no
    r100_v1        100                   sí
    r1000          1000                  no   (solo N_SEEDS_R1000 semillas; para ver
                                              si hay un óptimo único)

v1 es el autovector del mayor autovalor algebraico de A (el eje de la tesis).

Por semilla:  f (objetivo), n neutrales, |L_t| (D15: x_i = 0 y g_i > tau_t),
              POL_e, Cl4 (concordancia con izq/der de actor_coalitions.csv,
              como analysis_cl4_anchoring.py), p de POL_e frente a las réplicas
              del null de Cl1 (analysis_cl1_bipartition_null_draws.csv, que usa
              la semilla 42) y la tipología de L_t (como analysis_dividing_line.py).
Por par de semillas: NMI (3 etiquetas, todos los nodos), acuerdo de lado entre
              los asignados por ambas, Jaccard de neutrales y Jaccard de L_t.

Salidas: results/analysis_pcd_seeds_draws.csv    (una fila por corrida, con x)
         results/analysis_pcd_seeds.csv          (por semestre x configuración)
         results/analysis_pcd_seeds_summary.csv  (por configuración)
         results/analysis_pcd_seeds_line_types.csv (tipología de L_t por semilla)
Uso:     python scripts/analysis_pcd_seeds.py [N_SEEDS] [N_WORKERS]
"""

from __future__ import annotations

import contextlib
import io
import sys
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import normalized_mutual_info_score

from signed_cleavage.data.mart import load_interactions
from signed_cleavage.core.plane import plane_roles
from signed_cleavage.detectors.pcd import run_pcd
from signed_cleavage.graph.builder import build_snapshots, sparse_adjacency_matrix
from signed_cleavage.metrics.structural import polarization_per_edge as pol_e
from signed_cleavage.metrics.temporal import _principal_eigvec
from signed_cleavage.parallel import run_tasks
from signed_cleavage.paths import RESULTS_DIR as RESULTS

SEED, ALPHA, BETA, MAX_ITER = 42, 1.0, 0.01, 50
CONFIGS = {"r10": (10, False), "r10_v1": (10, True), "r100": (100, False),
           "r100_v1": (100, True), "r1000": (1000, False)}
N_SEEDS_R1000 = 10        # r1000 cuesta ~100 veces r10: menos semillas
JUNK = {"0", "nan", ""}
MIN_DEG_CL4, MIN_N_CL4 = 5, 8
TIPOS = ["blanco_comun", "cruzado_equilibrado", "puente", "un_bloque"]
ENC = {"0": 0, "+": 1, "-": -1}
_SNAPS: dict = {}


def _init() -> None:
    df = load_interactions()
    with contextlib.redirect_stdout(io.StringIO()):
        snaps = build_snapshots(df, window="semester", sign_rule="sum", k_min=3)
    for p, G in snaps.items():
        A, nodes = sparse_adjacency_matrix(G)
        A = A.tocsr()
        _SNAPS[p] = (A, nodes, np.sign(_principal_eigvec(A)).astype(int))


def task(t: tuple) -> dict:
    period, cfg, seed = t
    if not _SNAPS:
        _init()
    A, nodes, s1 = _SNAPS[period]
    n_restarts, use_v1 = CONFIGS[cfg]
    res = run_pcd(A, nodes, alpha=ALPHA, beta=BETA, n_restarts=n_restarts,
                  max_iter=MAX_ITER, seed=seed, init_x=s1 if use_v1 else None)
    return {"period": period, "config": cfg, "seed": seed,
            "objective": res.objective,
            "init_won": bool(use_v1 and res.n_restarts == n_restarts + 1),
            "x": "".join("+" if v > 0 else "-" if v < 0 else "0" for v in res.x)}


# ---- métricas de una partición -------------------------------------------- #

def classify_signs(pos_a: float, pos_b: float, to_a: int, to_b: int) -> str:
    """Igual que analysis_dividing_line.classify_signs."""
    if to_a and to_b:
        if pos_a > 0.5 and pos_b > 0.5:
            return "puente"
        if pos_a < 0.5 and pos_b < 0.5:
            return "blanco_comun"
        return "cruzado_equilibrado"
    return "un_bloque"


def line_members(A, nodes, x) -> list[dict]:
    """L_t de D15 (x_i = 0, g_i > tau_t), con g y tipo; como formal_line()."""
    C = A.tocoo()
    tau = BETA * (2 * max(int(np.sum(x == 1)), int(np.sum(x == -1))) + 1)
    out = []
    for i in np.where(x == 0)[0]:
        if str(nodes[i]) in JUNK:
            continue
        m = C.row == i
        nb, sg = C.col[m], C.data[m]
        to_a, to_b = x[nb] == 1, x[nb] == -1
        g = int(to_a.sum() + to_b.sum())
        if g <= tau:
            continue
        pa = float(np.mean(sg[to_a] > 0)) if to_a.any() else np.nan
        pb = float(np.mean(sg[to_b] > 0)) if to_b.any() else np.nan
        out.append({"actor": nodes[i], "g": g,
                    "tipo": classify_signs(pa, pb, int(to_a.sum()), int(to_b.sum()))})
    return out


def cl4(A, nodes, x, lab: pd.Series) -> tuple[float, int]:
    """Concordancia de Cl4 como analysis_cl4_anchoring.py (deg >= 5, izq/der)."""
    d = plane_roles(A, nodes, x, MIN_DEG_CL4, exclude=JUNK)
    d = d[d["actor"].map(lab).isin(["izq", "der"])]
    if len(d) < MIN_N_CL4 or d["actor"].map(lab).nunique() < 2:
        return np.nan, len(d)
    a = float(np.mean((d["block"].to_numpy() > 0) == (d["actor"].map(lab) == "izq").to_numpy()))
    return max(a, 1 - a), len(d)


def side_agreement(x: np.ndarray, y: np.ndarray) -> float:
    m = (x != 0) & (y != 0)
    if not m.any():
        return np.nan
    a = float(np.mean(x[m] == y[m]))
    return max(a, 1 - a)


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else np.nan


def per_run(d: pd.DataFrame, lab: pd.Series, null: pd.DataFrame
            ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Métricas por corrida y filas de L_t (con config y semilla)."""
    rows, lines = [], []
    for r in d.itertuples(index=False):
        A, nodes, _ = _SNAPS[r.period]
        x = np.array([ENC[c] for c in r.x])
        real = ~np.isin(np.asarray(nodes, dtype=object).astype(str), list(JUNK))
        L = line_members(A, nodes, x)
        acc, n4 = cl4(A, nodes, x, lab)
        pe = pol_e(A, x)
        nv = null.get(r.period, np.array([]))
        rows.append({"period": r.period, "config": r.config, "seed": r.seed,
                     "objective": r.objective, "init_won": r.init_won,
                     "n_neutral": int(np.sum((x == 0) & real)), "n_line": len(L),
                     "POL_e": pe, "cl1_p": (np.sum(nv >= pe) + 1) / (len(nv) + 1)
                     if len(nv) else np.nan,
                     "cl4_acc": acc, "cl4_n": n4})
        lines += [{"period": r.period, "config": r.config, "seed": r.seed, **m} for m in L]
    return pd.DataFrame(rows), pd.DataFrame(lines)


def pairwise(d: pd.DataFrame, lines: pd.DataFrame) -> pd.DataFrame:
    rows = []
    lt = lines.groupby(["period", "config", "seed"])["actor"].agg(set)
    for (p, cfg), g in d.groupby(["period", "config"]):
        nodes = _SNAPS[p][1]
        real = ~np.isin(np.asarray(nodes, dtype=object).astype(str), list(JUNK))
        xs = {s: np.array([ENC[c] for c in x]) for s, x in zip(g.seed, g.x)}
        fs = dict(zip(g.seed, g.objective))
        for s, t in combinations(sorted(xs), 2):
            x, y = xs[s], xs[t]
            rows.append({
                "period": p, "config": cfg,
                "nmi": normalized_mutual_info_score(x, y),
                "side_agree": side_agreement(x, y),
                "jac_neutral": jaccard(set(np.where((x == 0) & real)[0]),
                                       set(np.where((y == 0) & real)[0])),
                "jac_line": jaccard(lt.get((p, cfg, s), set()), lt.get((p, cfg, t), set())),
                "identical": bool(np.array_equal(x, y) or np.array_equal(x, -y)),
                "same_f": bool(abs(fs[s] - fs[t]) < 1e-9),
            })
    return pd.DataFrame(rows)


def line_types(lines: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    """Tabla 4.3 por (config, semilla): n y fracción de cada tipo por umbral de g."""
    out = []
    for (cfg, seed), _ in runs.groupby(["config", "seed"]):
        L = lines[(lines.config == cfg) & (lines.seed == seed)]
        for thr, lab in [(0, "toda"), (6, "g>=6"), (10, "g>=10")]:
            S = L[L.g >= thr]
            row = {"config": cfg, "seed": seed, "subset": lab, "n": len(S)}
            vc = S.tipo.value_counts(normalize=True)
            row.update({t: float(vc.get(t, 0.0)) for t in TIPOS})
            out.append(row)
    return pd.DataFrame(out)


def main() -> None:
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    n_workers = int(sys.argv[2]) if len(sys.argv) > 2 else None
    seeds = list(range(SEED, SEED + n_seeds))
    _init()
    periods = sorted(_SNAPS)
    tasks = [(p, c, s) for c in CONFIGS for p in periods
             for s in (seeds[:N_SEEDS_R1000] if c == "r1000" else seeds)]
    d = run_tasks(task, tasks, RESULTS / "analysis_pcd_seeds_draws.csv",
                  n_workers=n_workers, initializer=_init, resume=False, chunksize=2)
    d = d.sort_values(["config", "period", "seed"]).reset_index(drop=True)

    lab = pd.read_csv(RESULTS / "actor_coalitions.csv").set_index("actor")["bloque"]
    dr = pd.read_csv(RESULTS / "analysis_cl1_bipartition_null_draws.csv")
    null = {p: g.POL_e.dropna().to_numpy() for p, g in dr[dr.rep >= 0].groupby("period")}
    runs, lines = per_run(d, lab, null)
    pairs = pairwise(d, lines)
    pairs["same_f_distinct"] = pairs.same_f & ~pairs.identical   # óptimos empatados

    # f máximo visto por semestre en todas las corridas: ¿qué fracción lo alcanza?
    fmax = runs.groupby("period").objective.max()
    runs["at_fmax"] = np.isclose(runs.objective, runs.period.map(fmax), atol=1e-9)
    # NMI de cada corrida con la partición de mayor f vista en el semestre
    best = d.loc[d.groupby("period").objective.idxmax()].set_index("period").x
    runs["nmi_best"] = [normalized_mutual_info_score([ENC[c] for c in x], [ENC[c] for c in best[p]])
                        for p, x in zip(d.period, d.x)]
    # particiones distintas, sin contar el intercambio de etiquetas de bloque
    canon = d.x.map(lambda x: x.translate(str.maketrans("+-", "-+"))
                    if x.replace("0", "")[:1] == "-" else x)
    n_part = canon.groupby([d.period, d.config]).nunique().rename("n_distinct")

    agg_run = runs.groupby(["period", "config"]).agg(
        n_neutral_mean=("n_neutral", "mean"), n_neutral_min=("n_neutral", "min"),
        n_neutral_max=("n_neutral", "max"), n_line_mean=("n_line", "mean"),
        n_line_min=("n_line", "min"), n_line_max=("n_line", "max"),
        POL_e_mean=("POL_e", "mean"), POL_e_min=("POL_e", "min"), POL_e_max=("POL_e", "max"),
        cl1_p_max=("cl1_p", "max"), cl4_mean=("cl4_acc", "mean"), cl4_min=("cl4_acc", "min"),
        cl4_max=("cl4_acc", "max"), cl4_n_min=("cl4_n", "min"), cl4_n_max=("cl4_n", "max"),
        frac_at_fmax=("at_fmax", "mean"), nmi_best_mean=("nmi_best", "mean"),
        nmi_best_min=("nmi_best", "min"), init_won=("init_won", "mean"))
    agg_pair = pairs.groupby(["period", "config"]).agg(
        nmi_mean=("nmi", "mean"), nmi_min=("nmi", "min"),
        side_mean=("side_agree", "mean"), side_min=("side_agree", "min"),
        jac_neutral_mean=("jac_neutral", "mean"), jac_neutral_min=("jac_neutral", "min"),
        jac_line_mean=("jac_line", "mean"), jac_line_min=("jac_line", "min"),
        frac_identical=("identical", "mean"),
        frac_same_f_distinct=("same_f_distinct", "mean"))
    per = agg_run.join(agg_pair).join(n_part).reset_index()
    per.to_csv(RESULTS / "analysis_pcd_seeds.csv", index=False)

    # Por configuración: primero el promedio sobre semestres de cada semilla
    # (como se reporta en la tesis), luego media / mín / máx entre semillas.
    cl1_q95 = pd.read_csv(RESULTS / "analysis_cl1_bipartition_null.csv").set_index(
        "period")["POL_e_null_q95"]
    runs["above_q95"] = runs.POL_e > runs.period.map(cl1_q95)
    by_seed = runs.groupby(["config", "seed"]).agg(
        n_neutral=("n_neutral", "mean"), n_line=("n_line", "mean"),
        n_line_total=("n_line", "sum"), POL_e=("POL_e", "mean"),
        cl1_n_p05=("cl1_p", lambda v: int(np.sum(v < 0.05))),
        cl1_n_above_q95=("above_q95", "sum"), cl4=("cl4_acc", "mean"),
        cl4_periods=("cl4_acc", "count"), at_fmax=("at_fmax", "mean"),
        nmi_best=("nmi_best", "mean"), init_won=("init_won", "mean"))
    summ = []
    for cfg, g in by_seed.groupby(level="config"):
        row = {"config": cfg, "n_seeds": len(g)}
        for k in g.columns:
            row[f"{k}_mean"], row[f"{k}_min"], row[f"{k}_max"] = g[k].mean(), g[k].min(), g[k].max()
        pc = pairs[pairs.config == cfg]
        for k in ["nmi", "side_agree", "jac_neutral", "jac_line"]:
            row[f"{k}_pairs_mean"] = pc[k].mean()
            row[f"{k}_period_min"] = pc.groupby("period")[k].mean().min()
        row["frac_identical"] = pc.identical.mean()
        row["frac_same_f_distinct"] = pc.same_f_distinct.mean()
        summ.append(row)
    summ = pd.DataFrame(summ).set_index("config").loc[list(CONFIGS)].reset_index()
    summ.to_csv(RESULTS / "analysis_pcd_seeds_summary.csv", index=False)

    lt = line_types(lines, runs)
    lt.to_csv(RESULTS / "analysis_pcd_seeds_line_types.csv", index=False)

    # ---- reproducción del análisis principal (r10, semilla 42) ------------- #
    ref = runs[(runs.config == "r10") & (runs.seed == SEED)]
    ref_lt = lt[(lt.config == "r10") & (lt.seed == SEED) & (lt.subset == "toda")].iloc[0]
    print(f"\nReproducción r10/semilla {SEED}: |L| total {int(ref.n_line.sum())} (tesis 809); "
          f"Cl4 {ref.cl4_acc.mean():.4f} (analysis_cl4_anchoring {pd.read_csv(RESULTS / 'analysis_cl4_anchoring.csv').acc.mean():.4f}); "
          f"POL_e {ref.POL_e.mean():.4f}; blanco común {ref_lt.blanco_comun:.3f}")

    pd.set_option("display.width", 250)
    print("\n=== Resumen por configuración (medias entre semillas; [mín, máx]) ===")
    for r in summ.itertuples(index=False):
        print(f"{r.config:8s} NMI {r.nmi_pairs_mean:.3f} (peor semestre {r.nmi_period_min:.3f}) | "
              f"lado {r.side_agree_pairs_mean:.3f} | Jac neu {r.jac_neutral_pairs_mean:.3f} | "
              f"Jac L {r.jac_line_pairs_mean:.3f} | idénticas {r.frac_identical:.2f} | "
              f"neu {r.n_neutral_mean:.1f} | |L| {r.n_line_mean:.1f} [{r.n_line_min:.1f}, {r.n_line_max:.1f}] | "
              f"POL_e {r.POL_e_mean:.3f} [{r.POL_e_min:.3f}, {r.POL_e_max:.3f}] | "
              f"Cl1 p<0,05 {r.cl1_n_p05_mean:.1f} [{r.cl1_n_p05_min}, {r.cl1_n_p05_max}] | "
              f"Cl4 {r.cl4_mean:.3f} [{r.cl4_min:.3f}, {r.cl4_max:.3f}] | f máx {r.at_fmax_mean:.2f} | "
              f"NMI con mejor f {r.nmi_best_mean:.3f} | mismo f distinta {r.frac_same_f_distinct:.3f} | "
              f"gana v1 {r.init_won_mean:.2f}")
    print("\n=== Semestres más inestables (r10, NMI medio entre pares) ===")
    print(per[per.config == "r10"].sort_values("nmi_mean")[
        ["period", "nmi_mean", "nmi_min", "side_mean", "jac_neutral_mean", "jac_line_mean",
         "n_line_min", "n_line_max", "cl4_min", "cl4_max", "frac_at_fmax", "nmi_best_mean", "n_distinct"]
    ].head(8).round(3).to_string(index=False))
    print("\n=== Tipología de L_t entre semillas (media [mín, máx]) ===")
    for (cfg, sub), g in lt.groupby(["config", "subset"], sort=False):
        print(f"{cfg:8s} {sub:6s} n {g.n.mean():6.1f} [{g.n.min()}, {g.n.max()}] " + " ".join(
            f"{t} {g[t].mean():.2f} [{g[t].min():.2f}, {g[t].max():.2f}]" for t in TIPOS))


if __name__ == "__main__":
    main()
