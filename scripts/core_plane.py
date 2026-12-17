"""
scripts/core_plane.py
=====================
El nucleo polarizante vive en un PLANO bidimensional:
    eje X = grado (volumen / centralidad mediatica)
    eje Y = p_norm = pureza de alineacion con el clivaje

Esto resuelve el problema "p(i) ~ grado": ninguna dimension sola define el nucleo.
La taxonomia de 4 roles (H03) emerge de los cuadrantes:

    alto grado + alta pureza  -> NUCLEO ORGANIZADOR (lidera Y es consistente)
    alto grado + baja pureza  -> DISPUTADO (central pero con cruces de bloque)
    bajo grado + alta pureza  -> PERIFERIA LEAL (consistente pero marginal)
    bajo grado + baja pureza  -> NEUTRAL / RUIDO

Score compuesto del nucleo:
    core_score(i) = p_norm(i) * log(1 + degree(i))
    (premia simultaneamente pureza y volumen)
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from signed_cleavage.data.mart import load_interactions
from signed_cleavage.paths import RESULTS_DIR, FIGURES_DIR

from signed_cleavage.core.plane import plane_roles
from signed_cleavage.graph.builder import build_snapshots, sparse_adjacency_matrix

RESULTS = RESULTS_DIR
FIGURES = FIGURES_DIR
PERIOD  = "2021-H2"


def main():
    # Mismo corpus limpio que run.py stage 1-2 (H03); el CSV crudo de D: da un grafo
    # levemente distinto y p(i) dejaba de cuadrar con g(i).
    df = load_interactions()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    snaps = build_snapshots(df, window="semester", sign_rule="sum", k_min=3)
    scores = pd.read_csv(RESULTS / "stage2_nucleus" / "H03_node_scores.csv")
    G = snaps[PERIOD]
    A_s, nodes = sparse_adjacency_matrix(G)
    A_abs  = np.abs(A_s.toarray())
    degree = (A_abs > 0).sum(axis=1)

    sp = scores[scores["period"] == PERIOD].set_index("actor")
    p_obs  = np.array([sp.loc[n, "p_obs"] if n in sp.index else 0.0 for n in nodes])
    blocks = np.array([sp.loc[n, "block"] if n in sp.index else 0 for n in nodes])

    # Misma taxonomía que la persistencia (signed_cleavage.core.plane, maths D4): p_norm = p/g,
    # elegibles con bloque, g >= 1 y grado >= 5, umbrales en las medianas.
    d = plane_roles(A_s, nodes, blocks, min_deg=5)
    assert np.allclose(d["p_obs"].to_numpy(),
                       pd.Series(p_obs, index=nodes).loc[d["actor"]].to_numpy()), \
        "p(i) recalculado no coincide con H03_node_scores"
    d = d[["actor", "degree", "p_norm", "p_obs", "block", "core_score", "rol_plano"]]
    deg_med = d["degree"].median()
    pur_med = d["p_norm"].median()

    print(f"=== {PERIOD}: TOP-15 por CORE_SCORE (pureza x log-grado) ===")
    top = d.sort_values("core_score", ascending=False).head(15)
    print(top[["actor", "core_score", "degree", "p_norm", "block"]].to_string(index=False))

    print(f"\n=== DISTRIBUCION DE ROLES (plano grado x pureza) ===")
    print(d["rol_plano"].value_counts().to_string())

    # --- Figura: scatter del plano ---
    fig, ax = plt.subplots(figsize=(10, 7))
    colors = {"nucleo_organizador": "#c0392b", "disputado": "#e67e22",
              "periferia_leal": "#2980b9", "marginal": "#95a5a6"}
    for rol, c in colors.items():
        sub = d[d["rol_plano"] == rol]
        ax.scatter(sub["degree"], sub["p_norm"], c=c, label=rol.replace("_", " "),
                   alpha=0.7, s=40, edgecolors="white", linewidth=0.5)

    ax.axvline(deg_med, color="gray", linestyle=":", alpha=0.6)
    ax.axhline(pur_med, color="gray", linestyle=":", alpha=0.6)

    # Etiquetado curado: actores reconocibles, offsets dirigidos por rol
    # para evitar superposicion. Disputados -> etiqueta a la derecha;
    # organizadores -> etiqueta arriba-izquierda.
    disputados   = ["gabriel boric", "sebastián piñera", "yasna provoste",
                    "josé antonio kast", "sebastián sichel"]
    organizadores = ["camila vallejo", "giorgio jackson", "jaime bellolio",
                     "jaime naranjo", "karol cariola", "michelle bachelet"]
    idx = {r["actor"]: r for _, r in d.iterrows()}

    for name in disputados:
        if name in idx:
            r = idx[name]
            ax.annotate(name.title(), (r["degree"], r["p_norm"]),
                        fontsize=8, alpha=0.9, fontweight="bold",
                        xytext=(8, 0), textcoords="offset points",
                        ha="left", va="center")
    for k, name in enumerate(organizadores):
        if name in idx:
            r = idx[name]
            dy = 10 + (k % 3) * 6   # escalonar verticalmente para no chocar
            ax.annotate(name.title(), (r["degree"], r["p_norm"]),
                        fontsize=8, alpha=0.9,
                        xytext=(-5, dy), textcoords="offset points",
                        ha="right", va="bottom",
                        arrowprops=dict(arrowstyle="-", color="gray",
                                        alpha=0.4, lw=0.5))

    ax.set_xlabel("Grado (centralidad mediática / volumen)")
    ax.set_ylabel("Pureza de alineación  p(i)/g(i)")
    ax.set_title(f"Plano del núcleo polarizante — {PERIOD}\n"
                 "La visibilidad (grado) no determina el rol")
    ax.set_xscale("log")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.savefig(FIGURES / "fig5_core_plane.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nOK fig5_core_plane.png")

    d.to_csv(RESULTS / "core_plane_2021H2.csv", index=False)
    print(f"Guardado: core_plane_2021H2.csv")


if __name__ == "__main__":
    main()
