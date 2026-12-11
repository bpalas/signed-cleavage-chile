"""
scripts/analysis_bootstrap_ci.py
================================
IC bootstrap al 95 % para las medias observado / null que reporta la tesis
(revisión 2026-12-10, PR-04-ic-medias). Percentil, 10.000 remuestreos,
seed 42. La unidad de remuestreo es el semestre (o la transición, o el tema);
observado, null y diferencia se remuestrean con los mismos índices.

  Cl1   POL_e, CC^-, CC^+          analysis_cl1_bipartition_null.csv (25 semestres)
  Cl3   acuerdo de bloque, r, r sin signos
                                    analysis_stability_null.csv (24 transiciones)
  Cl4   concordancia de bloque      analysis_cl4_anchoring.csv (24 semestres)
        + bootstrap de actores dentro de cada semestre (semestres fijos),
          reconstruyendo los actores desde core_plane_temporal.csv y
          actor_coalitions.csv igual que analysis_cl4_anchoring.py
  Cl2   Align_T LTO y global        analysis_align_t_controls.csv (15 temas)

No re-corre ningún null: usa las medias null por unidad ya guardadas.

Salida: results/analysis_bootstrap_ci.csv
Uso:    python scripts/analysis_bootstrap_ci.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from signed_cleavage.metrics.bootstrap import paired_mean_ci, within_unit_ci
from signed_cleavage.paths import RESULTS_DIR as RESULTS

N_BOOT, SEED, MIN_N = 10_000, 42, 8


def best_acc(xy: np.ndarray) -> float:
    a = float(np.mean(xy[:, 0] == xy[:, 1]))
    return max(a, 1.0 - a)


def cl4_groups() -> tuple[list[str], list[np.ndarray]]:
    lab = pd.read_csv(RESULTS / "actor_coalitions.csv")
    plane = pd.read_csv(RESULTS / "core_plane_temporal.csv")
    d = plane.merge(lab[["actor", "bloque"]], on="actor", how="inner")
    d = d[d["bloque"].isin(["izq", "der"])]
    periods, groups = [], []
    for p, g in d.groupby("period"):
        if len(g) < MIN_N or g["bloque"].nunique() < 2:
            continue
        periods.append(p)
        groups.append(np.column_stack([(g["block"].to_numpy() > 0).astype(int),
                                       (g["bloque"].to_numpy() == "izq").astype(int)]))
    return periods, groups


def main() -> None:
    rows = []

    def add(clause, metric, unit, obs, null=None, thesis=""):
        r = paired_mean_ci(obs, null, n_boot=N_BOOT, seed=SEED)
        rows.append({"clause": clause, "metric": metric, "unit": unit,
                     "bootstrap": unit, "thesis_value": thesis, **r})

    c1 = pd.read_csv(RESULTS / "analysis_cl1_bipartition_null.csv")
    add("Cl1", "POL_e", "semestre", c1.POL_e_obs, c1.POL_e_null, "0,72 / 0,60")
    add("Cl1", "CC_neg", "semestre", c1.CC_neg_obs, c1.CC_neg_null, "0,93 / 0,88")
    add("Cl1", "CC_pos", "semestre", c1.CC_pos_obs, c1.CC_pos_null, "0,76 / 0,70")

    st = pd.read_csv(RESULTS / "analysis_stability_null.csv")
    add("Cl3", "acuerdo_bloque", "transicion", st.side_obs, st.side_null, "0,84 / 0,56")
    add("Cl3", "r_ejes", "transicion", st.r_obs, st.r_null, "0,72 / 0,46")
    add("Cl3", "r_sin_signos", "transicion", st.r_unsigned, None, "0,72")

    c4 = pd.read_csv(RESULTS / "analysis_cl4_anchoring.csv")
    add("Cl4", "concordancia", "semestre", c4.acc, c4.acc_null, "0,86 / 0,56")
    periods, groups = cl4_groups()
    chk = pd.Series([best_acc(g) for g in groups], index=periods)
    diff = (chk - c4.set_index("period").acc).abs().max()
    print(f"Cl4: {len(groups)} semestres; máx. |acc recalculada − CSV| = {diff:.4f}; "
          f"n por semestre {min(map(len, groups))}-{max(map(len, groups))}")
    r = within_unit_ci(groups, best_acc, n_boot=N_BOOT, seed=SEED)
    rows.append({"clause": "Cl4", "metric": "concordancia", "unit": "semestre",
                 "bootstrap": "actor_dentro_de_semestre", "thesis_value": "0,86", **r})
    for p, g in zip(periods, groups):    # IC por semestre (n de 9 a 15 al inicio)
        r = within_unit_ci([g], best_acc, n_boot=N_BOOT, seed=SEED)
        rows.append({"clause": "Cl4", "metric": f"concordancia_{p}", "unit": "actor",
                     "bootstrap": "actor", "thesis_value": "", **r, "n_units": len(g)})

    al = pd.read_csv(RESULTS / "analysis_align_t_controls.csv")
    add("Cl2", "Align_T_LTO", "tema", al.align_T_lto, al.sign_null_mean_lto, "0,73 / 0,54")
    add("Cl2", "Align_T_global_vs_label_null", "tema", al.align_T, al.label_null_mean, "")

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "analysis_bootstrap_ci.csv", index=False)
    show = out.copy()
    for c in show.select_dtypes("number").columns:
        show[c] = show[c].round(3)
    print(show.to_string(index=False))


if __name__ == "__main__":
    main()
