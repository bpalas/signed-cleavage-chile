"""
scripts/validation/compute_validation_metrics.py
================================================
Lee la(s) planilla(s) anotada(s) y computa las métricas de validación humana:
accuracy del signo LLM vs humano (con IC95 de Wilson), Cohen's kappa,
matriz de confusión, desglose por nivel de confianza y chequeo de sesgo.

Con dos anotadores, pasá ambas planillas para el kappa inter-anotador (mide
la confiabilidad de la tarea — sin esto no se sabe si el "gold" es sólido).

Uso:
    python scripts/validation/compute_validation_metrics.py --annotated gold_standard/validation_sample.xlsx
    python scripts/validation/compute_validation_metrics.py --annotated a1.xlsx --annotated2 a2.xlsx
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

VALID = {"positive", "negative", "neutral", "no_relacion"}


def _load(path: str) -> pd.DataFrame:
    cod = pd.read_excel(path, sheet_name="codificar")
    llm = pd.read_excel(path, sheet_name="_llm_oculto")
    idcol = cod.columns[0]   # "id"
    cod = cod[[idcol, "signo_humano"]].rename(columns={idcol: "id_arista"})
    m = cod.merge(llm[["id_arista", "sentiment_llm", "confianza"]], on="id_arista")
    m["signo_humano"] = m["signo_humano"].astype(str).str.strip().str.lower()
    m["sentiment_llm"] = m["sentiment_llm"].astype(str).str.strip().str.lower()
    return m


def _wilson(p: float, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0)
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotated", required=True)
    ap.add_argument("--annotated2", default=None)
    args = ap.parse_args()

    from sklearn.metrics import (accuracy_score, cohen_kappa_score,
                                 confusion_matrix)

    m = _load(args.annotated)
    n_blank = (~m["signo_humano"].isin(VALID)).sum()
    m = m[m["signo_humano"].isin(VALID)].copy()
    print(f"Aristas anotadas válidas: {len(m)}  (sin codificar: {n_blank})")

    # --- Cohen kappa inter-anotador (confiabilidad de la tarea) ---
    if args.annotated2:
        m2 = _load(args.annotated2)[["id_arista", "signo_humano"]].rename(
            columns={"signo_humano": "h2"})
        both = m.merge(m2, on="id_arista")
        both = both[both["h2"].isin(VALID)]
        agree = (both["signo_humano"] == both["h2"]).mean()
        k_inter = cohen_kappa_score(both["signo_humano"], both["h2"])
        print(f"\n[Inter-anotador]  n={len(both)}  acuerdo={agree:.1%}  "
              f"Cohen κ={k_inter:.3f}  "
              f"({_kappa_label(k_inter)})")

    # --- LLM vs humano, solo donde el humano confirma que HAY relación ---
    rel = m[m["signo_humano"] != "no_relacion"].copy()
    acc = accuracy_score(rel["signo_humano"], rel["sentiment_llm"])
    k = cohen_kappa_score(rel["signo_humano"], rel["sentiment_llm"])
    lo, hi = _wilson(acc, len(rel))
    norel = (m["signo_humano"] == "no_relacion").mean()

    print(f"\n[LLM vs humano]  n={len(rel)} (con relación real)")
    print(f"  Accuracy del signo : {acc:.1%}   (IC95 {lo:.1%}–{hi:.1%})")
    print(f"  Cohen κ            : {k:.3f}   ({_kappa_label(k)})")
    print(f"  Falsos positivos   : {norel:.1%} de las aristas el humano las marca SIN relación")

    labels = ["positive", "negative", "neutral"]
    cm = confusion_matrix(rel["signo_humano"], rel["sentiment_llm"], labels=labels)
    print("\n  Matriz de confusión (filas = humano, cols = LLM):")
    print("              " + "".join(f"{l[:4]:>8}" for l in labels))
    for i, l in enumerate(labels):
        print(f"    {l:<10}" + "".join(f"{cm[i, j]:>8}" for j in range(len(labels))))

    print("\n  Accuracy por nivel de confianza:")
    for c, g in rel.groupby("confianza", observed=True):
        a = accuracy_score(g["signo_humano"], g["sentiment_llm"])
        clo, chi = _wilson(a, len(g))
        print(f"    {c:<6}: {a:.1%}  (IC95 {clo:.1%}–{chi:.1%}, n={len(g)})")

    print("\n  Chequeo de sesgo (distribución de signos):")
    print(f"    humano: {rel['signo_humano'].value_counts().to_dict()}")
    print(f"    LLM   : {rel['sentiment_llm'].value_counts().to_dict()}")

    print("\n  Frase para la tesis (rellenar):")
    aa = ("dos anotadores" if args.annotated2 else "un anotador")
    print(f'    "Una muestra estratificada de {len(m)} aristas, recodificada por '
          f'{aa}, arrojó una accuracy de signo de {acc:.0%} (IC95 {lo:.0%}–{hi:.0%}); '
          f'la confianza «alta» alcanzó [ver arriba]."')


def _kappa_label(k: float) -> str:
    if k < 0.2: return "leve"
    if k < 0.4: return "aceptable"
    if k < 0.6: return "moderado"
    if k < 0.8: return "sustancial"
    return "casi perfecto"


if __name__ == "__main__":
    main()
