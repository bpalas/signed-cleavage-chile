"""
scripts/analysis_align_t_extra.py
=================================
Dos chequeos de Align_T (plan de defensa, punto 5).

(a) ¿Qué pasa fuera de la política? El corpus no está prefiltrado por tema,
    pero los 15 macro-temas analizados son políticos. Se cuenta cuántas
    interacciones de élite caen en temas no políticos (deporte, cultura,
    espectáculos; por palabras clave sobre el tema local del LLM) y, si hay
    pares suficientes, su Align_T con la partición global y su null de signos.

(b) ¿Por qué hay temas bajo el promedio? La Discusión propone que política de
    partidos, campaña, proceso constituyente y pensiones son espacios de
    competencia DENTRO de cada bloque. Se descompone la desalineación de cada
    macro-tema con la partición global:
        neg_intra = fracción de aristas intra-bloque que son negativas
        pos_inter = fracción de aristas inter-bloque que son positivas
    Si la hipótesis es cierta, los temas bajo el promedio deben tener
    neg_intra más alta, y pos_inter no necesariamente.

Salida: results/analysis_align_t_extra.csv
Uso:    python scripts/analysis_align_t_extra.py
"""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

from signed_cleavage.detectors.pcd import run_pcd
from signed_cleavage.graph.builder import adjacency_matrix, build_signed_graph
from signed_cleavage.metrics.alignment import topic_pair_table
from signed_cleavage.paths import RESULTS_DIR as RESULTS

SEED, N_PERM = 42, 1000
NONPOL = r"deport|f[úu]tbol|tenis|olimp|cultur|m[úu]sic|cine|teatro|arte|farándul|farandul|espect[áa]cul|televis|festival|literat"


def main() -> None:
    rng = np.random.default_rng(SEED)
    df = pd.read_parquet(RESULTS / "stage0_clean.parquet")
    m = pd.read_csv(RESULTS / "topic_macro_mapping.csv")
    df["macro"] = df["topic"].map(dict(zip(m["topic"], m["macro_topic"]))).fillna("otro")
    nonpol = df["topic"].str.lower().str.contains(NONPOL, regex=True, na=False)
    df.loc[nonpol & (df["macro"] == "otro"), "macro"] = "no_politico"

    with contextlib.redirect_stdout(io.StringIO()):
        G = build_signed_graph(df, sign_rule="sum", k_min=3)
        A, nodes = adjacency_matrix(G)
        res = run_pcd(A, nodes, alpha=1.0, beta=0.01, n_restarts=10, max_iter=50, seed=SEED)
    part = {res.nodes[i]: int(res.x[i]) for i in range(len(res.nodes))}

    grad = pd.read_csv(RESULTS / "analysis_align_t_controls.csv").set_index("macro_topic")["gradacion"]

    d = df[~df["macro"].isin(["otro", "politica"])].copy()
    d["topic"] = d["macro"]
    pairs = topic_pair_table(d, k_min=2)
    pairs["ba"] = pairs["a"].map(part).fillna(0)
    pairs["bb"] = pairs["b"].map(part).fillna(0)
    pairs = pairs[(pairs.ba != 0) & (pairs.bb != 0)]
    pairs["same"] = pairs.ba == pairs.bb

    rows = []
    for t, g in pairs.groupby("topic"):
        s = g["sign"].to_numpy()
        same = g["same"].to_numpy()
        align = float(np.mean(np.where(same, s > 0, s < 0)))
        null = [np.mean(np.where(same, p > 0, p < 0)) for p in (rng.permutation(s) for _ in range(N_PERM))]
        rows.append({
            "macro_topic": t,
            "n_interacciones": int((df["macro"] == t).sum()),
            "n_pares": len(g),
            "align_T_global": align,
            "sign_null_mean": float(np.mean(null)),
            "p_sign_null": (np.sum(np.array(null) >= align) + 1) / (N_PERM + 1),
            "neg_intra": float(np.mean(s[same] < 0)) if same.any() else np.nan,
            "pos_inter": float(np.mean(s[~same] > 0)) if (~same).any() else np.nan,
            "frac_intra": float(same.mean()),
            "gradacion": grad.get(t, "no_evaluado"),
        })
    out = pd.DataFrame(rows).sort_values("align_T_global", ascending=False)
    path = RESULTS / "analysis_align_t_extra.csv"
    out.to_csv(path, index=False)
    print(out.round(3).to_string(index=False))

    ev = out[out.gradacion.isin(["promedio", "bajo_promedio", "sobre_promedio"])]
    lo, rest = ev[ev.gradacion == "bajo_promedio"], ev[ev.gradacion != "bajo_promedio"]
    for col in ["neg_intra", "pos_inter"]:
        u = mannwhitneyu(lo[col], rest[col], alternative="greater")
        print(f"{col}: bajo_promedio {lo[col].mean():.3f} vs resto {rest[col].mean():.3f} "
              f"(Mann-Whitney unilateral p={u.pvalue:.3f})")
    print("Spearman align_T ~ neg_intra: %.2f (p=%.3f) | ~ pos_inter: %.2f (p=%.3f)" % (
        *spearmanr(ev.align_T_global, ev.neg_intra), *spearmanr(ev.align_T_global, ev.pos_inter)))
    no_pol = df["macro"] == "no_politico"
    print(f"interacciones no políticas (categoría no_politico, la analizada): "
          f"{int(no_pol.sum())} de {len(df)} ({100 * no_pol.mean():.2f} %); "
          f"coincidencias de palabras clave en cualquier macro-tema: {int(nonpol.sum())}")
    print(f"-> {path}")


if __name__ == "__main__":
    main()
