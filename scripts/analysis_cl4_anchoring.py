"""
scripts/analysis_cl4_anchoring.py
=================================
Cláusula Cl4 de DF4 (anclaje organizacional): ¿la bipartición de PCD
corresponde a los bloques políticos (izquierda/centroizquierda vs derecha)?

Por semestre, sobre los actores recurrentes con etiqueta estable (izq/der en
results/actor_coalitions.csv; los "ctr" se excluyen) que son no neutrales en
PCD ese semestre:
  acc     concordancia bloque PCD <-> bloque político, tomando la mejor de las
          dos asignaciones de etiqueta (la etiqueta de bloque de PCD es
          arbitraria por periodo)
  nmi     NMI entre ambas particiones
  p       null: 1000 permutaciones de las etiquetas políticas entre esos
          actores (P(acc_null >= acc_obs))
También: concordancia por rol del plano (organizador vs objeto disputado) y
fracción de actores "ctr" en cada bloque.

Las etiquetas vienen de la trayectoria pública de cada actor, revisadas con
asistencia de un LLM, sin contraste con registros oficiales
(ver scripts/build_actor_coalitions.py).

Sensibilidad a la regla de la Democracia Cristiana (guardada, no solo impresa):
  base          etiquetas tal cual
  dc_leal_izq   los DC que permanecieron en el partido (nota == "DC") -> izq
  provoste_ctr  Yasna Provoste -> ctr (la regla general para la DC)

Salidas: results/analysis_cl4_anchoring.csv (base, con q de BH)
         results/analysis_cl4_anchoring_sensitivity.csv (resumen por variante)
Uso:    set PYTHONIOENCODING=utf-8 && python scripts/analysis_cl4_anchoring.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control
from sklearn.metrics import normalized_mutual_info_score

from signed_cleavage.paths import RESULTS_DIR as RESULTS

SEED, N_PERM, MIN_N = 42, 1000, 8


def best_acc(x: np.ndarray, y: np.ndarray) -> float:
    a = float(np.mean(x == y))
    return max(a, 1.0 - a)


def label_variant(lab: pd.DataFrame, variant: str) -> pd.DataFrame:
    """Etiquetas bajo una variante de la regla de la DC (ver docstring)."""
    lab = lab.copy()
    if variant == "dc_leal_izq":
        lab.loc[lab["nota"].astype(str).str.strip() == "DC", "bloque"] = "izq"
    elif variant == "provoste_ctr":
        lab.loc[lab["actor"] == "yasna provoste", "bloque"] = "ctr"
    elif variant != "base":
        raise ValueError(variant)
    return lab


def anchoring(plane: pd.DataFrame, lab: pd.DataFrame, rng) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = plane.merge(lab[["actor", "bloque", "confianza"]], on="actor", how="inner")
    d = d[d["bloque"].isin(["izq", "der"])]
    rows = []
    for p, g in d.groupby("period"):
        if len(g) < MIN_N or g["bloque"].nunique() < 2:
            continue
        x = (g["block"].to_numpy() > 0).astype(int)
        y = (g["bloque"].to_numpy() == "izq").astype(int)
        acc = best_acc(x, y)
        null = np.array([best_acc(x, rng.permutation(y)) for _ in range(N_PERM)])
        row = {"period": p, "n": len(g), "acc": round(acc, 4),
               "acc_null": round(float(null.mean()), 4),
               "p": (np.sum(null >= acc) + 1) / (N_PERM + 1),
               "nmi": round(normalized_mutual_info_score(x, y), 4)}
        # mismo mapeo bloque->etiqueta para los roles
        flip = np.mean(x == y) < 0.5
        agree = (x != y) if flip else (x == y)
        for rol in ["nucleo_organizador", "disputado"]:
            m = (g["rol_plano"] == rol).to_numpy()
            row[f"acc_{rol}"] = round(float(agree[m].mean()), 4) if m.any() else np.nan
            row[f"n_{rol}"] = int(m.sum())
        rows.append(row)
    out = pd.DataFrame(rows)
    out["q_BH"] = false_discovery_control(out["p"], method="bh")
    return out, d


def main() -> None:
    lab = pd.read_csv(RESULTS / "actor_coalitions.csv")
    plane = pd.read_csv(RESULTS / "core_plane_temporal.csv")
    out, d = anchoring(plane, lab, np.random.default_rng(SEED))
    out.to_csv(RESULTS / "analysis_cl4_anchoring.csv", index=False)
    print(out.to_string(index=False))
    print(f"\nperiodos evaluados: {len(out)} | acc media {out.acc.mean():.3f} vs null {out.acc_null.mean():.3f}"
          f" | p<0,05 en {(out.p < 0.05).sum()}/{len(out)} | NMI medio {out.nmi.mean():.3f}")
    print(f"acc organizadores {out.acc_nucleo_organizador.mean():.3f} | "
          f"acc objetos disputados {out.acc_disputado.mean():.3f}")
    # solo etiquetas de confianza alta
    dh = d[d["confianza"] == "alta"]
    accs = []
    for p, g in dh.groupby("period"):
        if len(g) >= MIN_N and g["bloque"].nunique() == 2:
            accs.append(best_acc((g["block"] > 0).astype(int).to_numpy(),
                                 (g["bloque"] == "izq").astype(int).to_numpy()))
    print(f"solo confianza alta: acc media {np.mean(accs):.3f} en {len(accs)} periodos")

    summ = []
    for variant in ["base", "dc_leal_izq", "provoste_ctr"]:
        lv = label_variant(lab, variant)
        o, _ = anchoring(plane, lv, np.random.default_rng(SEED))
        summ.append({"variant": variant, "n_relabelled": int((lv["bloque"] != lab["bloque"]).sum()),
                     "n_periods": len(o), "acc": round(o.acc.mean(), 4),
                     "acc_null": round(o.acc_null.mean(), 4),
                     "sig_p05": int((o.p < 0.05).sum()), "sig_q05": int((o.q_BH < 0.05).sum()),
                     "fail_q05": ";".join(o.period[o.q_BH >= 0.05])})
    summ = pd.DataFrame(summ)
    summ.to_csv(RESULTS / "analysis_cl4_anchoring_sensitivity.csv", index=False)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
