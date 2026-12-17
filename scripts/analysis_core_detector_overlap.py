"""
scripts/analysis_core_detector_overlap.py
=========================================
Robustez DIRECTA del núcleo organizador ante el detector (H01 / PI3).


Antes la tesis argumentaba la robustez de forma indirecta (el NMI global
PCD–Eigensign sube de 0,13 a 0,30 al endurecer β). Aquí se mide el
solapamiento de los núcleos organizadores, snapshot por snapshot, entre tres
detectores de bipartición:

  - PCD       : x de H03_node_scores.csv (detector de la tesis; con neutrales)
  - SPONGE    : Cucuringu et al. (2019), variante simétrica, τ = 1, k = 2
                (todos los nodos asignados; ver signed_cleavage.detectors.sponge)
  - EIG       : signo del eigenvector dominante de A (relajación de Bonchi
                et al. 2019, todos los nodos asignados)
  - MINFRUST  : bipartición de mínima frustración por búsqueda local
                (familia de FAULTANA; signed_cleavage.detectors.minfrust)

A cada partición se le aplica la MISMA taxonomía del plano (signed_cleavage.core.plane)
y se compara el conjunto "nucleo_organizador" de a pares:
  J_obs  = Jaccard(núcleo_a, núcleo_b)
  J_null = Jaccard entre núcleo_a y conjuntos aleatorios del tamaño de núcleo_b,
           muestreados ESTRATIFICADOS POR DECIL DE GRADO entre los nodos
           elegibles (deg >= 5), 1000 draws. Controla que todo núcleo del plano
           favorece nodos de grado alto.
  lado   = fracción de nodos del núcleo común asignados al mismo bloque (tras
           alinear la etiqueta global de bloque).
Control de calidad por partición: fracción de aristas (entre nodos no
neutrales) que respetan la bipartición ("sat"); al azar ~0,5.

Nota de diagnóstico: SPONGE con k-means sobre 2 eigenvectores (receta del
paper) colapsa en estas redes en un bloque gigante con 2–5 nodos y sat < 0,5
(peor que el azar); por eso se usa la asignación por signo del primer
eigenvector generalizado (ver docstring de signed_cleavage.detectors.sponge).

Salida: results/analysis_core_detector_overlap.csv (+ resumen en consola)
Uso:    set PYTHONIOENCODING=utf-8 && python scripts/analysis_core_detector_overlap.py
"""

from __future__ import annotations

import contextlib
import io
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.sparse.linalg import eigsh
from sklearn.metrics import normalized_mutual_info_score

from signed_cleavage.data.mart import load_interactions
from signed_cleavage.core.plane import plane_roles
from signed_cleavage.detectors.minfrust import run_minfrust
from signed_cleavage.detectors.sponge import run_sponge
from signed_cleavage.graph.builder import build_snapshots, sparse_adjacency_matrix
from signed_cleavage.paths import RESULTS_DIR as RESULTS

SEED, N_NULL, MIN_DEG = 42, 1000, 5


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a | b) else np.nan


def degree_matched_null(target: set, ref_nodes: list, pool: pd.Series,
                        rng, n_draw: int) -> np.ndarray:
    dec = pd.qcut(pool.rank(method="first"), 10, labels=False)
    by_dec = {d: dec.index[dec == d].to_numpy() for d in range(10)}
    need = dec.loc[[n for n in ref_nodes if n in dec.index]].value_counts()
    out = np.empty(n_draw)
    for k in range(n_draw):
        s = set()
        for d, c in need.items():
            s.update(rng.choice(by_dec[d], size=min(c, len(by_dec[d])), replace=False))
        out[k] = jaccard(target, s)
    return out


def satisfied(A, x) -> float:
    C = A.tocoo()
    m = (C.row < C.col) & (x[C.row] != 0) & (x[C.col] != 0)
    ok = np.where(x[C.row[m]] == x[C.col[m]], C.data[m] > 0, C.data[m] < 0)
    return float(ok.mean()) if m.sum() else np.nan


def eig_full(A) -> np.ndarray:
    n = A.shape[0]
    _, v = eigsh(A.astype(float), k=1, which="LA", v0=np.ones(n) / np.sqrt(n))
    x = np.sign(v[:, 0]).astype(int)
    x[x == 0] = 1
    return x


def side_agreement(common: set, xa: dict, xb: dict, align_nodes: list) -> float:
    if not common or not align_nodes:
        return np.nan
    flip = np.mean([xa[n] == xb[n] for n in align_nodes]) < 0.5
    return float(np.mean([(xa[n] == -xb[n]) if flip else (xa[n] == xb[n])
                          for n in common]))


def main() -> None:
    rng = np.random.default_rng(SEED)
    df = load_interactions()
    with contextlib.redirect_stdout(io.StringIO()):
        snaps = build_snapshots(df, window="semester", sign_rule="sum", k_min=3)
    scores = pd.read_csv(RESULTS / "stage2_nucleus" / "H03_node_scores.csv")
    # WHY: el actor basura "0"/"nan" participó en PCD; se conserva al construir
    # x (fiel a la partición) y se excluye de los núcleos comparados.
    JUNK = {"0", "nan", ""}

    rows = []
    for period in sorted(snaps):
        A, nodes = sparse_adjacency_matrix(snaps[period])
        sp = scores[scores["period"] == period].set_index("actor")
        xs = {
            "pcd": np.array([sp.loc[n, "block"] if n in sp.index else 0 for n in nodes]),
            "sponge": run_sponge(A, nodes, seed=SEED).x,
            "eig": eig_full(A),
            "minfrust": run_minfrust(A, nodes, seed=SEED).x,
        }
        deg = pd.Series(np.asarray((abs(A) > 0).sum(axis=1)).ravel(), index=nodes)
        pool = deg[deg >= MIN_DEG]
        cores, xd = {}, {}
        row = {"period": period, "n_eligible": len(pool)}
        for name, x in xs.items():
            r = plane_roles(A, nodes, x, MIN_DEG, exclude=JUNK)
            cores[name] = {a for a in r.loc[r["rol_plano"] == "nucleo_organizador", "actor"]
                           if str(a) not in JUNK}
            xd[name] = dict(zip(nodes, x))
            row[f"sat_{name}"] = round(satisfied(A, x), 4)
            row[f"core_{name}"] = len(cores[name])
        for a, b in combinations(xs, 2):
            null = degree_matched_null(cores[a], sorted(cores[b]), pool, rng, N_NULL)
            j = jaccard(cores[a], cores[b])
            both = [n for n in nodes if xd[a][n] != 0 and xd[b][n] != 0]
            row[f"J_{a}_{b}"] = round(j, 4)
            row[f"Jnull_{a}_{b}"] = round(float(np.nanmean(null)), 4)
            row[f"p_{a}_{b}"] = (np.sum(null >= j) + 1) / (N_NULL + 1)
            row[f"side_{a}_{b}"] = side_agreement(cores[a] & cores[b], xd[a], xd[b], both)
            row[f"nmi_{a}_{b}"] = round(normalized_mutual_info_score(
                [xd[a][n] for n in both], [xd[b][n] for n in both]), 4)
        rows.append(row)
        print(f"{period}: sat pcd={row['sat_pcd']:.2f} sponge={row['sat_sponge']:.2f} "
              f"eig={row['sat_eig']:.2f} | J pcd-sp={row['J_pcd_sponge']:.2f} "
              f"(null {row['Jnull_pcd_sponge']:.2f}) pcd-eig={row['J_pcd_eig']:.2f} "
              f"(null {row['Jnull_pcd_eig']:.2f}) sp-eig={row['J_sponge_eig']:.2f} "
              f"(null {row['Jnull_sponge_eig']:.2f})")

    out = pd.DataFrame(rows)
    path = RESULTS / "analysis_core_detector_overlap.csv"
    out.to_csv(path, index=False)
    print("\n=== RESUMEN (medias sobre 25 snapshots) ===")
    for name in ["pcd", "sponge", "eig", "minfrust"]:
        print(f"sat {name}: {out[f'sat_{name}'].mean():.3f}  núcleo medio: {out[f'core_{name}'].mean():.1f}")
    for a, b in combinations(["pcd", "sponge", "eig", "minfrust"], 2):
        print(f"{a}–{b}: J={out[f'J_{a}_{b}'].mean():.3f} vs null {out[f'Jnull_{a}_{b}'].mean():.3f}; "
              f"p<0,05 en {(out[f'p_{a}_{b}'] < 0.05).sum()}/{len(out)}; "
              f"lado={out[f'side_{a}_{b}'].mean():.3f}; NMI global={out[f'nmi_{a}_{b}'].mean():.3f}")
    print(f"-> {path}")


if __name__ == "__main__":
    main()
