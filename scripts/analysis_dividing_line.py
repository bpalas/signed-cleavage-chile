"""
scripts/analysis_dividing_line.py
=================================
Exploración del conjunto neutral de PCD («línea divisoria»), sin suponer de
antemano qué es. Tres lecturas posibles, no excluyentes:

  (L1) LÍNEA DIVISORIA: los neutrales están entre los bloques: posición
       cercana a cero en el eje espectral y vínculos hacia AMBOS bloques.
  (L2) FUERA DEL CONFLICTO: los neutrales son periferia: pocos vínculos, a un
       solo bloque o a otros neutrales; el eje no los ordena.
  (L3) SEGUNDA ESTRUCTURA: entre neutrales hay conflicto organizado propio
       (un eje que la bipartición no captura).

Por periodo (partición PCD con los parámetros de la tesis; eje = eigenvector
dominante u_1 de A, escalado por max|u_1|):

  posición    |u_1| mediano de neutrales vs. no neutrales; AUC de |u_1| para
              separar no neutrales de neutrales (0,5 = sin separación)
  grado       grado mediano de neutrales vs. no neutrales
  vínculos    fracción de aristas de cada neutral hacia cada bloque y hacia
              neutrales; tipo de neutral:
                aislado_eje  todas sus aristas van a neutrales
                un_bloque    aristas a un solo bloque
                ambos        aristas a los dos bloques (candidato a puente)
              entre los «ambos»: fracción de aristas positivas a cada lado;
              «puente» = positivo hacia los dos bloques
  L3          POL_e del subgrafo inducido por los neutrales con PCD re-corrido,
              frente a 200 permutaciones de signos de ese subgrafo
  persistencia  P(neutral en t+1 | neutral en t) entre actores presentes en
              ambos periodos, frente a la tasa base de neutrales en t+1

Salida: results/analysis_dividing_line.csv (por periodo)
        results/analysis_dividing_line_actors.csv (neutrales recurrentes)
Uso:    python scripts/analysis_dividing_line.py [N_NULL]
"""

from __future__ import annotations

import contextlib
import io
import sys
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from signed_cleavage.detectors.pcd import pcd_blocks
from signed_cleavage.metrics.structural import polarization_per_edge as pol_e
from signed_cleavage.graph.builder import build_snapshots, sparse_adjacency_matrix
from signed_cleavage.metrics.dividing_line import formal_line as _formal_line
from signed_cleavage.metrics.temporal import _principal_eigvec, permute_signs
from signed_cleavage.paths import RESULTS_DIR as RESULTS

SEED = 42
PCD_KW = dict(alpha=1.0, beta=0.01, n_restarts=10, max_iter=50, seed=SEED)
JUNK = {"0", "nan", ""}


def pcd(A, nodes):
    return pcd_blocks(A, nodes, **PCD_KW)


def neutral_subgraph_pol(A, nodes, neu_idx, rng, n_null):
    if len(neu_idx) < 10:
        return np.nan, np.nan, 0
    S = A[neu_idx][:, neu_idx].tocsr()
    m = S.nnz // 2
    if m < 10:
        return np.nan, np.nan, m
    sub_nodes = [nodes[i] for i in neu_idx]
    obs = pol_e(S, pcd(S, sub_nodes))
    null = np.array([pol_e(P, pcd(P, sub_nodes))
                     for P in (permute_signs(S, rng) for _ in range(n_null))])
    null = null[~np.isnan(null)]
    # Si el observado ya está en el máximo (POL_e = 1, subgrafo perfectamente
    # balanceado), ningún nulo puede superarlo: la prueba no es informativa.
    informative = len(null) and not np.isnan(obs) and obs < 1 - 1e-9
    p = (np.sum(null >= obs) + 1) / (len(null) + 1) if informative else np.nan
    return obs, p, m


BETA = PCD_KW["beta"]


def formal_line(A, nodes, x, period: str):
    """Línea divisoria de D15 (lógica en signed_cleavage.metrics.dividing_line)."""
    return _formal_line(A, nodes, x, period, beta=BETA, junk=JUNK)


def report_line(L: pd.DataFrame, per: pd.DataFrame) -> None:
    """Resumen de la línea divisoria formal (D15) y contraste con el centro."""
    from scipy.stats import fisher_exact
    L.to_csv(RESULTS / "analysis_dividing_line_formal.csv", index=False)
    print("\n=== Línea divisoria formal (D15) ===")
    print(f"tau_t: {per.tau.min():.2f}-{per.tau.max():.2f}; violaciones de |nu|<=tau: "
          f"{int(per.neutrality_violations.sum())}")
    print(f"actores en L_t por periodo: media {per.n_line.mean():.1f} "
          f"(rango {per.n_line.min()}-{per.n_line.max()}); filas {len(L)}")
    if L.empty:
        return
    both = (L.to_a > 0) & (L.to_b > 0)
    print(f"con aristas a ambos bloques: {both.mean():.2f}; aristas a A/B/neutrales: "
          f"{L.to_a.sum() / L.deg.sum():.2f}/{L.to_b.sum() / L.deg.sum():.2f}/"
          f"{L.to_neutral.sum() / L.deg.sum():.2f}")
    print(f"|nu|/g mediano {L.abs_nu_over_g.median():.2f} vs cota tau/g mediana "
          f"{L.bound_tau_over_g.median():.2f}")
    print(L.tipo.value_counts(normalize=True).round(2).to_string())
    lab = pd.read_csv(RESULTS / "actor_coalitions.csv").set_index("actor")["bloque"]
    df = pd.read_parquet(RESULTS / "stage0_clean.parquet")
    with contextlib.redirect_stdout(io.StringIO()):
        snaps = build_snapshots(df, window="semester", sign_rule="sum", k_min=3)
    inline = set(zip(L.period, L.actor))
    recs = []
    for period, G in snaps.items():
        A, nodes = sparse_adjacency_matrix(G)
        x = pcd(A.tocsr(), nodes)
        tau = per.set_index("period").loc[period, "tau"]
        C = A.tocoo()
        for i, nm in enumerate(nodes):
            if nm not in lab.index:
                continue
            nb = C.col[C.row == i]
            g = int(np.sum(x[nb] != 0))
            if g > tau:   # elegible para L_t por volumen
                recs.append({"bloque": lab[nm], "in_line": (period, nm) in inline})
    R = pd.DataFrame(recs)
    t = R.groupby("bloque").in_line.agg(["mean", "size"])
    print("\nP(en L_t | elegible por volumen) según etiqueta de bloque")
    print(t.round(3).to_string())
    ct = pd.crosstab(R.bloque == "ctr", R.in_line)
    odds, p = fisher_exact(ct.values)
    print(f"centro vs izquierda+derecha: OR={odds:.2f}, Fisher p={p:.3g}")
    pd.DataFrame([{"bloque": b, "p_in_line": t.loc[b, "mean"], "n": int(t.loc[b, "size"])}
                  for b in t.index]
                 + [{"bloque": "OR_centro", "odds_ratio": odds, "fisher_p": p}]
                 ).to_csv(RESULTS / "analysis_dividing_line_centre.csv", index=False)


def main() -> None:
    n_null = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    rng = np.random.default_rng(SEED)
    df = pd.read_parquet(RESULTS / "stage0_clean.parquet")
    with contextlib.redirect_stdout(io.StringIO()):
        snaps = build_snapshots(df, window="semester", sign_rule="sum", k_min=3)

    rows, prev, neutral_count, present_count = [], None, Counter(), Counter()
    types_by_actor = {}
    line_rows = []
    for period, G in snaps.items():
        A, nodes = sparse_adjacency_matrix(G)
        A = A.tocsr()
        n = len(nodes)
        x = pcd(A, nodes)
        u = _principal_eigvec(A)
        u = u / np.max(np.abs(u))
        deg = np.asarray((abs(A) > 0).sum(axis=1)).ravel()
        neu = x == 0
        names = np.asarray(nodes, dtype=object).astype(str)
        real = ~np.isin(names, list(JUNK))

        C = A.tocoo()
        fsum, frows = formal_line(A, nodes, x, period)
        line_rows.extend(frows)
        types = Counter()
        bridge, both_pos_frac = 0, []
        for i in np.where(neu & real)[0]:
            nb = C.col[C.row == i]
            sg = C.data[C.row == i]
            to_a, to_b = x[nb] == 1, x[nb] == -1
            if not (to_a.any() or to_b.any()):
                t = "aislado_eje"
            elif to_a.any() and to_b.any():
                t = "ambos"
                pa, pb = np.mean(sg[to_a] > 0), np.mean(sg[to_b] > 0)
                both_pos_frac.append((pa + pb) / 2)
                if pa > 0.5 and pb > 0.5:
                    bridge += 1
            else:
                t = "un_bloque"
            types[t] += 1
            types_by_actor.setdefault(names[i], Counter())[t] += 1
            neutral_count[names[i]] += 1
        for i in np.where(real)[0]:
            present_count[names[i]] += 1

        nn = (~neu) & real
        auc = roc_auc_score(nn[real], np.abs(u[real])) if neu[real].any() and nn.any() else np.nan
        e_neu = np.isin(C.row, np.where(neu)[0]) & (C.row < C.col) | \
            np.isin(C.col, np.where(neu)[0]) & (C.row < C.col)
        pol_n, p_n, m_n = neutral_subgraph_pol(A, nodes, np.where(neu)[0], rng, n_null)

        pers = base = np.nan
        if prev is not None:
            pnames, pneu = prev
            common = [k for k, nm in enumerate(names) if nm in pnames and real[k]]
            if common:
                was = np.array([pneu[pnames[names[k]]] for k in common])
                now = neu[common]
                pers = float(now[was].mean()) if was.any() else np.nan
                base = float(now.mean())
        prev = ({nm: k for k, nm in enumerate(names)}, neu)

        n_neu = int((neu & real).sum())
        rows.append({
            "period": period, "n_nodes": n, "n_neutral": n_neu,
            "frac_neutral": n_neu / int(real.sum()),
            "abs_u_neutral": float(np.median(np.abs(u[neu & real]))) if n_neu else np.nan,
            "abs_u_blocks": float(np.median(np.abs(u[nn]))),
            "auc_absu_blocks_vs_neutral": auc,
            "deg_neutral": float(np.median(deg[neu & real])) if n_neu else np.nan,
            "deg_blocks": float(np.median(deg[nn])),
            "frac_edges_touching_neutral": float(e_neu.sum() / (C.row < C.col).sum()),
            "type_aislado_eje": types["aislado_eje"] / max(n_neu, 1),
            "type_un_bloque": types["un_bloque"] / max(n_neu, 1),
            "type_ambos": types["ambos"] / max(n_neu, 1),
            "bridges_pos_both": bridge / max(n_neu, 1),
            "ambos_pos_frac": float(np.mean(both_pos_frac)) if both_pos_frac else np.nan,
            "neutral_sub_edges": m_n, "neutral_sub_POL_e": pol_n, "neutral_sub_p": p_n,
            "persist_neutral": pers, "base_neutral": base,
            "tau": fsum["tau"], "n_line": fsum["n_line"], "neutrality_violations": fsum["violations"],
        })
        r = rows[-1]
        print(f"{period} neu={n_neu:3d} ({r['frac_neutral']:.2f}) |u| neu/bloq="
              f"{r['abs_u_neutral']:.3f}/{r['abs_u_blocks']:.3f} AUC={r['auc_absu_blocks_vs_neutral']:.2f} "
              f"tipos ais/uno/ambos={r['type_aislado_eje']:.2f}/{r['type_un_bloque']:.2f}/{r['type_ambos']:.2f} "
              f"puentes={r['bridges_pos_both']:.2f} subPOL={r['neutral_sub_POL_e']:.2f} (p={r['neutral_sub_p']:.3f})",
              flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "analysis_dividing_line.csv", index=False)

    act = pd.DataFrame([
        {"actor": a, "n_neutral": neutral_count[a], "n_present": present_count[a],
         **{f"n_{k}": v for k, v in types_by_actor[a].items()}}
        for a in neutral_count]).fillna(0)
    act["frac_neutral"] = act.n_neutral / act.n_present
    act = act.sort_values(["n_neutral", "frac_neutral"], ascending=False)
    act.to_csv(RESULTS / "analysis_dividing_line_actors.csv", index=False)

    print("\nMedias sobre periodos")
    print(out.drop(columns=["period"]).mean(numeric_only=True).round(3).to_string())
    print(f"\nsubgrafo neutral polarizado (p<0,05): {(out.neutral_sub_p < 0.05).sum()}/"
          f"{out.neutral_sub_p.notna().sum()} informativos; saturados (POL_e=1, no "
          f"informativos): {(out.neutral_sub_POL_e >= 1 - 1e-9).sum()}")
    report_line(pd.DataFrame(line_rows), out)
    print("\nNeutrales más recurrentes")
    print(act.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
