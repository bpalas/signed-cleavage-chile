"""
scripts/rerun_all.py
====================
Re-ejecuta, en orden, todo lo que produce las cifras de la tesis a partir de
results/stage0_clean.parquet. Un log por paso en results/logs/.

    python scripts/rerun_all.py            # todo
    python scripts/rerun_all.py --from 12  # retomar desde el paso 12
    python scripts/rerun_all.py --list     # ver los pasos

Tiempo aproximado en 4 núcleos: 30-40 minutos (los nulls de procedimiento
dominan).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from signed_cleavage.paths import EXPERIMENTS_DIR as ROOT, RESULTS_DIR

LOGS = RESULTS_DIR / "logs"

STEPS: list[list[str]] = [
    ["run.py", "--edges", "-", "--stages", "1", "2", "3", "4", "--force-stage", "1", "2", "3", "4"],
    ["scripts/analysis_descriptives.py"],
    # núcleo y roles (apéndice)
    ["scripts/core_persistence_pnorm.py"],
    ["scripts/analysis_core_benchmark_null.py"],
    ["scripts/subgraph_benchmark_temporal.py"],
    ["scripts/analysis_core_validation_temporal.py"],
    ["scripts/analysis_core_detector_overlap.py"],
    ["scripts/analysis_pnorm_denominator.py"],
    ["scripts/analysis_pnorm_degree_null.py"],
    ["scripts/analysis_core_procedure_null.py", "500", "2"],
    # cláusulas del clivaje
    ["scripts/analysis_cl1_bipartition_null.py", "200", "2"],
    ["scripts/analysis_cl1_global.py", "1000"],
    ["scripts/analysis_cl4_anchoring.py"],
    ["scripts/analysis_align_t_fdr.py"],
    ["scripts/analysis_align_t_dyad_lto.py"],
    ["scripts/analysis_align_t_controls.py"],
    ["scripts/analysis_align_t_kmin3.py"],
    ["scripts/analysis_align_t_extra.py"],
    ["scripts/analysis_stability_null.py"],
    ["scripts/analysis_stability_lags.py"],
    # ~2 h con 16 workers: propagación del error de extracción (Ap. C).
    ["scripts/analysis_extraction_error.py", "--n-rep", "20", "--n-null", "50"],
    ["scripts/analysis_estallido_power.py"],
    ["scripts/analysis_axis_localization.py"],
    # espectro, intensidad y línea divisoria
    ["scripts/analysis_kappa.py"],
    ["scripts/analysis_kappa_rank1_null.py"],
    ["scripts/analysis_kappa_power.py", "200", "100"],
    ["scripts/analysis_pol_size.py"],
    ["scripts/analysis_pol_fixed_size.py", "600", "40"],
    ["scripts/analysis_pol_fixed_size.py", "600", "40", "--nodes", "265"],
    ["scripts/analysis_pol_fixed_size.py", "290", "50"],
    ["scripts/analysis_pol_trend.py"],
    ["scripts/analysis_scalar_indices.py"],
    ["scripts/analysis_realignment_window.py"],
    ["scripts/analysis_dividing_line.py", "200"],
    ["scripts/analysis_dividing_line_persistence.py"],
    ["scripts/analysis_entity_ambiguity.py"],
    ["scripts/sensitivity.py"],
    ["scripts/analysis_beta_clauses.py", "100", "2"],
    ["scripts/analysis_beta_align_lto.py"],
    ["scripts/analysis_spectral_weight.py"],
    ["scripts/check_projection_blocks.py"],
    ["scripts/core_plane.py"],
    ["scripts/core_normalized.py"],
    ["scripts/analysis_pcd_seeds.py", "30", "4"],
    ["scripts/analysis_bootstrap_ci.py"],
    ["scripts/make_figures.py"],
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", type=int, default=1)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list:
        for i, s in enumerate(STEPS, 1):
            print(f"{i:2d}  {' '.join(s)}")
        return
    LOGS.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONWARNINGS": "ignore"}
    t_all = time.time()
    for i, step in enumerate(STEPS, 1):
        if i < args.start:
            continue
        name = Path(step[0]).stem
        log = LOGS / f"{i:02d}_{name}.log"
        t0 = time.time()
        with open(log, "w", encoding="utf-8") as fh:
            rc = subprocess.call([sys.executable, *step], cwd=ROOT, stdout=fh,
                                 stderr=subprocess.STDOUT, env=env)
        status = "ok" if rc == 0 else f"FALLÓ (código {rc})"
        print(f"[{i:2d}/{len(STEPS)}] {name:38s} {time.time() - t0:7.1f}s  {status}", flush=True)
        if rc != 0:
            print(f"   ver {log}")
            sys.exit(rc)
    print(f"listo en {(time.time() - t_all) / 60:.1f} min")


if __name__ == "__main__":
    main()
