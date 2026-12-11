"""
scripts/analysis_extraction_error.py
====================================
Propagación del error de extracción a las cláusulas (revisión 2026-12-10,
PR-07-propagacion-error). Lógica en signed_cleavage.validation.error_propagation.

Condiciones (sobre results/stage0_clean.parquet, antes de agregar a pares):
  base                 sin perturbar (1 réplica; mismo n_null que el resto)
  flip_uniform_<ε>     invierte round(ε·N) signos al azar
  flip_offroster_<ε>   el mismo número de inversiones, solo en interacciones
                       con algún actor fuera del roster
  thin                 pérdida de interacciones según el recall observado
                       (0,52 con ambos actores en el roster; 0,33 con uno o ninguno)
  thin_flip_offroster_0.10   las dos cosas a la vez (peor caso)
con ε ∈ {0,02; 0,065; 0,10}. Roster = los 145 actores de
results/actor_coalitions.csv: el roster de élite del gold (tipo roster_actor)
no está disponible como lista fuera de los artículos del gold.

Por réplica se recalculan, por semestre: POL_e frente a su null de
procedimiento (N_NULL réplicas de signos permutados, por defecto 50 en vez de
las 200 del script original), el acuerdo de bloque de Cl3 (null de 50), la
concordancia de Cl4 (1000 permutaciones de etiquetas) y, sobre la red
agregada, el Align_T leave-topic-out medio de los 15 macro-temas (null de
signos de 1000).

Salidas: results/analysis_extraction_error.csv        (resumen por condición)
         results/analysis_extraction_error_reps.csv   (una fila por réplica)
         results/analysis_extraction_error_draws.csv  (una fila por tarea)
Uso:    set PYTHONIOENCODING=utf-8 && python scripts/analysis_extraction_error.py
          [--n-rep 20] [--n-null 50] [--workers N] [--periods 2019-H2 ...]
          [--conditions base thin ...] [--results-dir results]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

from signed_cleavage.parallel import run_tasks
from signed_cleavage.paths import RESULTS_DIR
from signed_cleavage.validation import error_propagation as ep

EPS = (0.02, 0.065, 0.10)
CONDITIONS = {"base": (0.0, "uniform", False)}
CONDITIONS.update({f"flip_uniform_{e}": (e, "uniform", False) for e in EPS})
CONDITIONS.update({f"flip_offroster_{e}": (e, "off_roster", False) for e in EPS})
CONDITIONS["thin"] = (0.0, "uniform", True)
CONDITIONS["thin_flip_offroster_0.1"] = (0.10, "off_roster", True)
COND_ID = {c: i for i, c in enumerate(CONDITIONS)}
MIN_EDGES_TOPIC = 50
KEYS = ["kind", "cond", "rep", "period", "n_nodes", "POL_e", "POL_e_null", "POL_e_p",
        "cl4_n", "cl4_acc", "cl4_acc_null", "cl4_p", "side_mean", "side_null_mean",
        "side_n", "side_sig", "align_lto_mean", "align_null_mean", "align_n_topics",
        "align_sig_q"]

_S: dict = {}


def _init(n_null: int) -> None:
    df = pd.read_parquet(RESULTS_DIR / "stage0_clean.parquet")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).reset_index(drop=True)
    m = pd.read_csv(RESULTS_DIR / "topic_macro_mapping.csv")
    df["macro"] = df["topic"].map(dict(zip(m["topic"], m["macro_topic"]))).fillna("otro")
    df["period"] = ep.semester(df["date"]).to_numpy()
    labels = pd.read_csv(RESULTS_DIR / "actor_coalitions.csv")
    # Temas válidos fijados en la red sin perturbar (como el script original)
    dm = df[~df["macro"].isin(["politica", "otro"])].copy()
    dm["topic"] = dm["macro"]
    sizes = ep.topic_pair_table(dm, k_min=ep.K_MIN_TOPIC).groupby("topic").size()
    _S.update(df=df, labels=labels, n_null=n_null,
              n_roster=ep.roster_count(df, set(labels["actor"])),
              topics=sorted(sizes[sizes >= MIN_EDGES_TOPIC].index))


def _perturbed(cond: str, rep: int) -> pd.DataFrame:
    eps, mode, thin = CONDITIONS[cond]
    rng = np.random.default_rng([ep.SEED, COND_ID[cond], rep])
    return ep.perturb(_S["df"], _S["n_roster"], eps, mode, thin, rng)


def _rng(cond, rep, *extra) -> np.random.Generator:
    return np.random.default_rng([ep.SEED, COND_ID[cond], rep, *extra])


def task(t: tuple) -> dict:
    kind, cond, rep, period = t
    row = dict.fromkeys(KEYS, np.nan)
    row.update(kind=kind, cond=cond, rep=rep, period=period)
    df = _perturbed(cond, rep)
    n_null = _S["n_null"]
    if kind == "pole":
        A, nodes = ep.snapshot_matrix(df[df["period"] == period])
        if A is None:
            return row
        y, h = int(period[:4]), int(period[-1])
        obs, null, p, x = ep.pole_with_null(A, nodes, n_null, _rng(cond, rep, y, h, 1))
        acc, acc_null, p4, n4 = ep.cl4_concordance(A, nodes, x, _S["labels"],
                                                   _rng(cond, rep, y, h, 2))
        row.update(n_nodes=len(nodes), POL_e=obs, POL_e_null=null, POL_e_p=p,
                   cl4_n=n4, cl4_acc=acc, cl4_acc_null=acc_null, cl4_p=p4)
    elif kind == "cl3":
        mats = {p: ep.snapshot_matrix(g) for p, g in df.groupby("period")}
        s = ep.side_agreement_series(mats, n_null, _rng(cond, rep, 3))
        row.update(side_mean=s["side"].mean(), side_null_mean=s["side_null"].mean(),
                   side_n=int(s["side"].notna().sum()), side_sig=int((s["p_side"] < 0.05).sum()))
    elif kind == "align":
        a = ep.align_t_lto(df, _S["topics"])
        ok = a["p"].notna()
        q = false_discovery_control(a.loc[ok, "p"], method="bh") if ok.any() else []
        row.update(align_lto_mean=a["align_T_lto"].mean(), align_null_mean=a["null_mean"].mean(),
                   align_n_topics=int(a["align_T_lto"].notna().sum()),
                   align_sig_q=int((np.asarray(q) < 0.05).sum()))
    return row


def per_replica(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (cond, rep), g in d.groupby(["cond", "rep"]):
        pole = g[g.kind == "pole"]
        r = {"cond": cond, "rep": rep}
        if len(pole):
            ok = pole["POL_e_p"].notna()
            q = false_discovery_control(pole.loc[ok, "POL_e_p"], method="bh")
            c4 = pole[pole["cl4_p"].notna()]
            q4 = false_discovery_control(c4["cl4_p"], method="bh") if len(c4) else []
            r.update(n_periods=int(ok.sum()), POL_e=pole["POL_e"].mean(),
                     POL_e_null=pole["POL_e_null"].mean(),
                     POL_e_gap=(pole["POL_e"] - pole["POL_e_null"]).mean(),
                     POL_e_sig_p=int((pole["POL_e_p"] < 0.05).sum()),
                     POL_e_sig_q=int((q < 0.05).sum()),
                     POL_e_fail_q=";".join(pole.loc[ok, "period"][q >= 0.05]),
                     cl4_n_periods=len(c4), cl4_acc=c4["cl4_acc"].mean(),
                     cl4_acc_null=c4["cl4_acc_null"].mean(),
                     cl4_sig_p=int((c4["cl4_p"] < 0.05).sum()),
                     cl4_sig_q=int((np.asarray(q4) < 0.05).sum()))
        for kind, cols in [("cl3", ["side_mean", "side_null_mean", "side_n", "side_sig"]),
                           ("align", ["align_lto_mean", "align_null_mean",
                                      "align_n_topics", "align_sig_q"])]:
            s = g[g.kind == kind]
            if len(s):
                r.update({c: s.iloc[0][c] for c in cols})
        rows.append(r)
    return pd.DataFrame(rows)


def summarise(reps: pd.DataFrame) -> pd.DataFrame:
    num = [c for c in reps.columns if c not in ("cond", "rep", "POL_e_fail_q")]
    base = reps[reps.cond == "base"][num].mean()
    rows = []
    for cond in [c for c in CONDITIONS if c in set(reps.cond)]:
        g = reps[reps.cond == cond]
        eps, mode, thin = CONDITIONS[cond]
        r = {"cond": cond, "eps": eps, "flip_mode": mode if eps > 0 else "",
             "thin": thin, "n_rep": len(g)}
        for c in num:
            r[f"{c}_mean"] = g[c].mean()
            r[f"{c}_min"] = g[c].min()
            r[f"{c}_max"] = g[c].max()
            r[f"{c}_delta"] = g[c].mean() - base.get(c, np.nan)
        fails = pd.Series(";".join(g["POL_e_fail_q"].fillna("")).split(";"))
        fails = fails[fails != ""].value_counts()
        r["POL_e_fail_q_freq"] = ";".join(f"{p}:{n}" for p, n in fails.items())
        rows.append(r)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-rep", type=int, default=20)
    ap.add_argument("--n-null", type=int, default=50)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--periods", nargs="*", default=None)
    ap.add_argument("--conditions", nargs="*", default=list(CONDITIONS))
    ap.add_argument("--kinds", nargs="*", default=["pole", "cl3", "align"])
    ap.add_argument("--results-dir", default=None,
                    help="carpeta de salida (default: results/; usar results_<algo> en pruebas)")
    args = ap.parse_args()
    out_dir = Path(args.results_dir) if args.results_dir else RESULTS_DIR

    _init(args.n_null)
    periods = args.periods or sorted(_S["df"]["period"].unique())
    tasks = []
    for cond in args.conditions:
        for rep in range(1 if cond == "base" else args.n_rep):
            if "pole" in args.kinds:
                tasks += [("pole", cond, rep, p) for p in periods]
            if "cl3" in args.kinds:
                tasks.append(("cl3", cond, rep, ""))
            if "align" in args.kinds:
                tasks.append(("align", cond, rep, ""))
    # las tareas largas (align) primero, para balancear el pool
    tasks.sort(key=lambda t: {"align": 0, "cl3": 1, "pole": 2}[t[0]])
    d = run_tasks(task, tasks, out_dir / "analysis_extraction_error_draws.csv",
                  n_workers=args.workers, initializer=_init, initargs=(args.n_null,),
                  resume=False, chunksize=1)
    reps = per_replica(d)
    reps.to_csv(out_dir / "analysis_extraction_error_reps.csv", index=False)
    summ = summarise(reps)
    summ.to_csv(out_dir / "analysis_extraction_error.csv", index=False)
    show = ["cond", "n_rep"] + [c for c in summ.columns if c.endswith("_mean") and any(
        c.startswith(k) for k in ("POL_e", "POL_e_sig", "cl4_acc", "cl4_sig", "side_mean",
                                  "side_sig", "align_lto", "align_sig"))]
    print(summ[show].round(3).to_string(index=False))
    print(f"-> {out_dir / 'analysis_extraction_error.csv'}")


if __name__ == "__main__":
    main()
