"""
scripts/make_figures.py
=======================
Genera las figuras de la tesis (salvo fig5_core_plane) a partir de los resultados
de las Stages 1-4. Salida en figures/ (PNG 300 dpi para LaTeX).

Uso:
    python scripts/make_figures.py
"""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FuncFormatter

ROOT    = Path(__file__).parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

# Estilo de tesis: figuras de ~6,4 in de ancho que se incluyen a \textwidth
# (14,2 cm), de modo que 10 pt en la figura quedan en ~8,5 pt impresos.
# Sin títulos (los da el caption), decimales con coma y paleta común.
plt.rcParams.update({
    "font.size": 10,
    "axes.labelsize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 100,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.formatter.use_mathtext": True,
})

ESTALLIDO = "2019-H2"

# Paleta común a todas las figuras
C_POL = "#c0392b"      # POL_e / fracción negativa / núcleo organizador
C_CCNEG = "#2980b9"    # CC^- (antagonismo inter-bloque)
C_R = "#8e44ad"        # correlación del eje
C_SIDE = "#16a085"     # acuerdo de bloque
C_BARS = "#bdc3c7"     # volumen (aristas) de fondo
C_EVENT = "#4d4d4d"    # marca del estallido social
PERIOD_TICK = 6.5      # tamaño de las etiquetas de semestre


def _coma(v, _pos=None):
    """Formatea un número con coma decimal (es-CL)."""
    return f"{v:g}".replace(".", ",")


def _dec(v, nd=2):
    return f"{v:.{nd}f}".replace(".", ",")


def _comma_axis(*axes, which="y"):
    for ax in axes:
        if which in ("y", "both"):
            ax.yaxis.set_major_formatter(FuncFormatter(_coma))
        if which in ("x", "both"):
            ax.xaxis.set_major_formatter(FuncFormatter(_coma))


def _period_index(periods):
    """Convierte etiquetas '2014-H1' en posiciones x ordenadas."""
    return list(range(len(periods)))


# ============================================================ #
# FIG 1 — Polarización temporal (POL + CC_neg)
# ============================================================ #

def fig1_pol_temporal():
    """Polarización por arista (POL_e) y antagonismo CC⁻, con el volumen del
    snapshot de fondo. POL = xᵀAx/|S| ya no se grafica: correlaciona r = 0,96
    con el número de aristas (ver scripts/analysis_pol_size.py)."""
    df = pd.read_csv(RESULTS / "analysis_pol_size.csv")
    df = df.sort_values("period").reset_index(drop=True)
    x = _period_index(df["period"])

    fig, ax1 = plt.subplots(figsize=(6.4, 3.4))
    ax2 = ax1.twinx()
    ax2.bar(x, df["n_edges"], color=C_BARS, alpha=0.5, width=0.7,
            label="Aristas (eje derecho)")
    ax2.set_ylabel("Aristas por semestre", color="#7f8c8d")
    ax2.tick_params(axis="y", labelcolor="#7f8c8d")
    ax2.spines["right"].set_visible(True)
    ax2.grid(False)
    ax1.set_zorder(ax2.get_zorder() + 1)
    ax1.patch.set_visible(False)

    ax1.plot(x, df["POL_e"], "o-", color=C_POL, linewidth=1.8, markersize=4,
             label=r"$\mathrm{POL}_e$ (polarización por arista)")
    ax1.plot(x, df["CC_neg"], "s--", color=C_CCNEG, linewidth=1.4, markersize=3.5,
             alpha=0.85, label=r"$\mathrm{CC}^-$ (antagonismo inter-bloque)")
    ax1.set_ylim(0, 1.05)
    ax1.set_xlabel("Semestre")
    ax1.set_ylabel(r"$\mathrm{POL}_e$, $\mathrm{CC}^-$")
    _comma_axis(ax1)

    if ESTALLIDO in df["period"].values:
        idx = df[df["period"] == ESTALLIDO].index[0]
        ax1.axvline(idx, color=C_EVENT, linestyle=":", linewidth=1.2)
        ax1.annotate("Estallido\n(oct. 2019)", xy=(idx, 0.08), xytext=(idx + 0.3, 0.08),
                     fontsize=7.5, color=C_EVENT)

    ax1.set_xticks(x)
    ax1.set_xticklabels(df["period"], rotation=90, fontsize=PERIOD_TICK)
    l1, b1 = ax1.get_legend_handles_labels()
    l2, b2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, b1 + b2, loc="lower left", framealpha=0.95)

    fig.savefig(FIGURES / "fig1_pol_temporal.png")
    plt.close(fig)
    print("OK fig1_pol_temporal.png")


# ============================================================ #
# FIG 2 — Persistencia del núcleo polarizante
# ============================================================ #

def fig2_nucleo_persistencia():
    """Persistencia de roles en el plano (grado, p_norm) — ver core_persistence_pnorm.py.

    Celda oscura = nucleo organizador; celda clara = objeto central disputado.
    Se muestran los actores con >= 5 periodos como organizadores o >= 10 como
    disputados (incluye a las figuras presidenciales como contraste).
    """
    plane = pd.read_csv(RESULTS / "core_plane_temporal.csv")
    pers = pd.read_csv(RESULTS / "core_persistence_pnorm.csv", index_col="actor")
    sel = pers[(pers["nucleo_organizador"] >= 5) | (pers["disputado"] >= 10)]
    sel = sel.sort_values(["nucleo_organizador", "disputado"], ascending=False)
    actors_sorted = sel.index.tolist()

    periods = sorted(plane["period"].unique())
    pidx = {p: i for i, p in enumerate(periods)}
    code = {"nucleo_organizador": 2, "disputado": 1}
    M = np.zeros((len(actors_sorted), len(periods)))
    aidx = {a: i for i, a in enumerate(actors_sorted)}
    for _, row in plane[plane["actor"].isin(aidx)].iterrows():
        M[aidx[row["actor"]], pidx[row["period"]]] = code.get(row["rol_plano"], 0)

    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    cmap = ListedColormap(["#f4f4f4", "#f5b041", "#c0392b"])
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.imshow(M, aspect="auto", cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
    ax.grid(False)

    ax.set_xticks(range(len(periods)))
    ax.set_xticklabels(periods, rotation=90, fontsize=PERIOD_TICK)
    ax.set_yticks(range(len(actors_sorted)))
    ax.set_yticklabels(
        [f"{a.title()}  ({int(sel.loc[a, 'nucleo_organizador'])}/"
         f"{int(sel.loc[a, 'disputado'])})" for a in actors_sorted], fontsize=7)
    ax.set_xlabel("Semestre")
    for side in ("top", "right"):
        ax.spines[side].set_visible(True)
    ax.legend(handles=[Patch(color=C_POL, label="Núcleo organizador"),
                       Patch(color="#f5b041", label="Objeto central disputado")],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)

    if ESTALLIDO in pidx:
        ax.axvline(pidx[ESTALLIDO], color=C_EVENT, linestyle=":", linewidth=1.5)

    fig.savefig(FIGURES / "fig2_nucleo_persistencia.png")
    plt.close(fig)
    print(f"OK fig2_nucleo_persistencia.png ({len(actors_sorted)} actores)")


# ============================================================ #
# FIG 3 — Align_T por macro-tema
# ============================================================ #

def fig3_align_t():
    """Align_T por macro-tema con los dos controles de circularidad.

    Fuente: results/analysis_align_t_controls.csv (analysis_align_t_controls.py).
    - Barra: Align_T con la partición global (todas las interacciones).
    - Banda gris: null de etiquetas (±2σ), el Align_T esperado de un "tema"
      arbitrario del mismo tamaño -> lectura de gradación.
    - Rombo: test de H3 -- Align_T con el eje estimado sin ninguna interacción
      de los pares de actores del tema (analysis_align_t_dyad_lto.csv).
    - Línea roja: media del null de permutación de signos de ese test.
    """
    df = pd.read_csv(RESULTS / "analysis_align_t_controls.csv")
    dy = pd.read_csv(RESULTS / "analysis_align_t_dyad_lto.csv")
    df = df.merge(dy[["macro_topic", "align_T_dyad_lto", "sign_null_mean"]],
                  on="macro_topic", how="left", validate="one_to_one")
    assert df["align_T_dyad_lto"].notna().all(), "faltan temas en dyad_lto"
    df = df.sort_values("align_T", ascending=True).reset_index(drop=True)
    colors = {"sobre_promedio": "#27ae60", "promedio": "#95a5a6",
              "bajo_promedio": "#e67e22"}

    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    y = np.arange(len(df))
    ax.barh(y, df["align_T"], color=[colors[g] for g in df["gradacion"]], alpha=0.85)
    lo = df["label_null_mean"] - 2 * df["label_null_std"]
    hi = df["label_null_mean"] + 2 * df["label_null_std"]
    for yi, a, b in zip(y, lo, hi):
        ax.plot([a, b], [yi, yi], color="#2c3e50", linewidth=6, alpha=0.35,
                solid_capstyle="butt")
    ax.scatter(df["align_T_dyad_lto"], y, marker="D", color="#2c3e50", s=16, zorder=3,
               label=r"$\mathrm{Align}_T$ con el eje estimado sin los pares del tema")
    ax.axvline(df["sign_null_mean"].mean(), color=C_POL, linestyle="--",
               linewidth=1.3, label="Azar por permutación de signos (media)")

    ax.set_yticks(y)
    nombres = {"ddhh_conflicto": "DD.HH. y memoria", "migracion": "Migración",
               "genero_identidad": "Género e identidad",
               "acusacion_constitucional": "Acusación constitucional",
               "educacion": "Educación", "gobierno_gestion": "Gestión de gobierno",
               "campana_electoral": "Campaña electoral", "pension_afp": "Pensiones / AFP",
               "politica_partidos": "Política de partidos"}
    ax.set_yticklabels([nombres.get(t, t.replace("_", " ").capitalize())
                        for t in df["macro_topic"]], fontsize=8)
    ax.set_xlabel(r"$\mathrm{Align}_T$ (fracción de aristas del tema que respetan el eje)")
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    handles = [Patch(color=colors["sobre_promedio"], label="Sobre el promedio (q < 0,05)"),
               Patch(color=colors["promedio"], label="En el promedio"),
               Patch(color=colors["bajo_promedio"], label="Bajo el promedio (q < 0,05)"),
               Line2D([0], [0], color="#2c3e50", linewidth=6, alpha=0.35,
                      label=r"$\it{Null}$ de etiquetas ($\pm 2\sigma$)"),
               *ax.get_legend_handles_labels()[0]]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              ncol=2, frameon=False, fontsize=7.5)
    ax.set_xlim(0.4, 1)
    _comma_axis(ax, which="x")

    fig.savefig(FIGURES / "fig3_align_t.png")
    plt.close(fig)
    print("OK fig3_align_t.png")


# ============================================================ #
# FIG 4 — Estabilidad temporal (eigenvector L^±)
# ============================================================ #

def fig4_estabilidad():
    """Estabilidad del eje entre semestres consecutivos: |corr| del eigenvector
    dominante de A y acuerdo de bloque, cada uno con su null de permutación de
    signos (scripts/analysis_stability_null.py)."""
    df = pd.read_csv(RESULTS / "analysis_stability_null.csv")
    labels = [f"{a[2:]}→{b[2:]}" for a, b in zip(df["period"], df["period_next"])]
    x = np.arange(len(df))

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(x, df["r_obs"], "o-", color=C_R, linewidth=1.8, markersize=4,
            label=f"Correlación del eje, $r$ (media {_dec(df['r_obs'].mean())})")
    ax.plot(x, df["r_null"], ":", color=C_R, linewidth=1.2,
            label=rf"$\it{{null}}$ de signos (media {_dec(df['r_null'].mean())})")
    ax.plot(x, df["side_obs"], "s-", color=C_SIDE, linewidth=1.6, markersize=3.5,
            label=f"Acuerdo de bloque (media {_dec(df['side_obs'].mean())})")
    ax.plot(x, df["side_null"], ":", color=C_SIDE, linewidth=1.2,
            label=rf"$\it{{null}}$ de signos (media {_dec(df['side_null'].mean())})")
    imin = int(df["r_obs"].idxmin())
    ax.annotate("mínimo: transición\nelectoral 2016–17", xy=(imin, df["r_obs"].min()),
                xytext=(imin + 1.5, df["r_obs"].min() - 0.12), fontsize=7.5, color=C_POL,
                arrowprops=dict(arrowstyle="->", color=C_POL))
    if "2019-H2" in df["period_next"].values:
        k = int(df.index[df["period_next"] == "2019-H2"][0])
        ax.axvline(k + 0.5, color=C_EVENT, linestyle=":", linewidth=1.2)
        ax.text(k + 0.6, 0.96, "Estallido", color=C_EVENT, fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=90, fontsize=PERIOD_TICK)
    ax.set_ylabel("Estabilidad entre $t$ y $t+1$")
    ax.set_xlabel("Transición semestral")
    ax.set_ylim(0, 1.02)
    _comma_axis(ax)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
              frameon=False, fontsize=7)

    fig.savefig(FIGURES / "fig4_estabilidad.png")
    plt.close(fig)
    print("OK fig4_estabilidad.png")


# ============================================================ #
# FIG 7 — Descriptivos de la red signada (Cap. 4)
# ============================================================ #

def fig7_descriptivos():
    """Panel A: aristas y fracción negativa por semestre. Panel B: CCDF del
    grado en tres semestres (scripts/analysis_descriptives.py)."""
    d = pd.read_csv(RESULTS / "analysis_descriptives.csv").sort_values("period")
    dg = pd.read_csv(RESULTS / "analysis_degree_distribution.csv")
    x = _period_index(d["period"])

    fig, (ax1, ax3) = plt.subplots(1, 2, figsize=(6.6, 3.0),
                                   gridspec_kw={"width_ratios": [1.6, 1]})
    ax1.bar(x, d["n_edges"], color=C_BARS, alpha=0.9, label="Aristas")
    ax1.set_ylabel("Aristas por semestre")
    ax1.set_ylim(0, d["n_edges"].max() * 1.3)   # espacio para la leyenda
    ax1.set_xticks(x)
    ax1.set_xticklabels(d["period"], rotation=90, fontsize=PERIOD_TICK - 1)
    ax2 = ax1.twinx()
    ax2.plot(x, d["frac_neg"], "o-", color=C_POL, markersize=3, linewidth=1.4,
             label="Fracción de aristas negativas")
    ax2.set_ylim(0, 1)
    ax2.set_ylabel("Fracción negativa", color=C_POL)
    ax2.spines["right"].set_visible(True)
    ax2.grid(False)
    _comma_axis(ax2)
    l1, b1 = ax1.get_legend_handles_labels()
    l2, b2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, b1 + b2, loc="upper left", fontsize=7, framealpha=0.95)
    ax1.set_title("(A)", loc="left", fontsize=10)

    for per, col in [("2015-H1", C_CCNEG), ("2019-H2", C_R), ("2021-H2", C_POL)]:
        k = np.sort(dg.loc[dg["period"] == per, "degree"].to_numpy())
        ccdf = 1.0 - np.arange(len(k)) / len(k)
        ax3.loglog(k, ccdf, ".", color=col, markersize=3, label=per)
    ax3.set_xlabel("Grado $k$")
    ax3.set_ylabel(r"$P(K \geq k)$")
    ax3.legend(fontsize=7)
    ax3.set_title("(B)", loc="left", fontsize=10)

    fig.tight_layout()
    fig.savefig(FIGURES / "fig7_descriptivos.png")
    plt.close(fig)
    print("OK fig7_descriptivos.png")


if __name__ == "__main__":
    print("Generando figuras...")
    fig1_pol_temporal()
    fig2_nucleo_persistencia()
    fig3_align_t()
    fig4_estabilidad()
    fig7_descriptivos()
    print(f"\nFiguras guardadas en: {FIGURES}")
