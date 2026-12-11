"""
scripts/validation/compare_three.py
===================================
Comparación de tres vías sobre la mini-planilla de prueba: TU codificación
(hoja `codificar`) vs el LLM extractor (`_llm_oculto`) vs Claude (`_claude_oculto`).

Reporta:
- Tu accuracy vs el LLM (la cota que interesa).
- κ inter-anotador TÚ ↔ Claude (¿coincide tu criterio con el del modelo revisor?).
- κ Claude ↔ LLM (ya conocido, ~0.6).
- Tabla fila por fila de los tres juicios.

Uso:  python scripts/validation/compare_three.py   (default: gold_standard/validation_prueba20.xlsx)
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from signed_cleavage.paths import GOLD_DIR

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

VALID = {"positive", "negative", "neutral", "no_relacion"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=str(GOLD_DIR / "validation_prueba20.xlsx"))
    args = ap.parse_args()

    from sklearn.metrics import accuracy_score, cohen_kappa_score

    cod = pd.read_excel(args.file, sheet_name="codificar")
    llm = pd.read_excel(args.file, sheet_name="_llm_oculto")
    cla = pd.read_excel(args.file, sheet_name="_claude_oculto")

    idcol = cod.columns[0]
    you = cod[[idcol, "signo_humano"]].rename(
        columns={idcol: "id", "signo_humano": "tu"})
    you["tu"] = you["tu"].astype(str).str.strip().str.lower()
    llm = llm.rename(columns={"id_arista": "id", "sentiment_llm": "llm"})
    cla = cla.rename(columns={"id_arista": "id", "signo_claude": "claude"})

    df = you.merge(llm[["id", "llm"]], on="id").merge(cla[["id", "claude"]], on="id")
    done = df[df["tu"].isin(VALID)].copy()
    if len(done) == 0:
        print("Todavía no codificaste nada en la hoja 'codificar' (columna signo_humano).")
        return
    print(f"Filas codificadas por vos: {len(done)} de {len(df)}\n")

    print(" id   TÚ           LLM          CLAUDE       acuerdo")
    for _, r in done.sort_values("id").iterrows():
        tag = "3/3" if r.tu == r.llm == r.claude else (
              "tú=cl" if r.tu == r.claude else (
              "tú=llm" if r.tu == r.llm else "los 3 ≠"))
        print(f"  {int(r.id):>2}  {r.tu:<12} {r.llm:<12} {r.claude:<12} {tag}")

    rel = done[done["tu"] != "no_relacion"]
    print()
    if len(rel):
        acc = accuracy_score(rel["tu"], rel["llm"])
        print(f"TU accuracy vs LLM (n={len(rel)} con relación): {acc:.0%}")
    k_you_cla = cohen_kappa_score(done["tu"], done["claude"])
    k_cla_llm = cohen_kappa_score(df["claude"], df["llm"])
    print(f"κ inter-anotador  TÚ ↔ Claude : {k_you_cla:.3f}")
    print(f"κ                 Claude ↔ LLM: {k_cla_llm:.3f}")
    fp = (done["tu"] == "no_relacion").mean()
    print(f"Falsos positivos del extractor que detectaste: {fp:.0%}")


if __name__ == "__main__":
    main()
