"""
scripts/validation/make_validation_sample.py
============================================
Genera la planilla de validación humana ("gold standard") de la extracción de
signos del LLM. Muestrea aristas estratificadas por (confianza × sentiment)
de forma uniforme sobre TODO el crudo (muestreo bottom-k, sin depender del
orden del archivo) y produce un .xlsx listo para codificar A CIEGAS.

El `sentiment` del LLM se guarda en una hoja OCULTA (`_llm_oculto`) para no
anclar al anotador; `compute_validation_metrics.py` lo recupera para comparar.

Uso:
    python scripts/validation/make_validation_sample.py --raw "D:/.../edgelist_grande_full.csv"
    python scripts/validation/make_validation_sample.py --n-per-stratum 40
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

from signed_cleavage.paths import GOLD_DIR
from signed_cleavage.validation.sampling import BottomKSampler, context_window

HERE = GOLD_DIR
DEFAULT_RAW = "data/raw/edgelist_grande_full.csv"
USECOLS = ["publish_date", "title", "body", "from_node_label", "to_node_label",
           "sentiment", "evidencia", "descripcion", "confianza"]
CONF = ["alta", "media"]
SIGNS = ["positive", "negative", "neutral"]   # 6 estratos = CONF × SIGNS
SEED = 42
CTX_CHARS = 1200   # fragmento del artículo (centrado en la evidencia) que ve el anotador


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=DEFAULT_RAW)
    ap.add_argument("--n-per-stratum", type=int, default=40,
                    help="aristas por estrato (6 estratos -> 240 por defecto)")
    ap.add_argument("--out", default=str(HERE / "validation_sample.xlsx"))
    args = ap.parse_args()

    raw = Path(args.raw)
    if not raw.exists():
        raise SystemExit(f"[ERROR] crudo no encontrado: {raw}")

    target = args.n_per_stratum
    sampler = BottomKSampler(k=target, strata=["confianza", "sentiment"], seed=SEED)

    print(f"Leyendo {raw.name} completo por chunks (muestreo uniforme por estrato "
          f"confianza × sentiment)...")
    for ch in pd.read_csv(raw, usecols=USECOLS, chunksize=100_000, low_memory=False):
        ch = ch[ch["confianza"].isin(CONF) & ch["sentiment"].isin(SIGNS)]
        ch = ch.dropna(subset=["from_node_label", "to_node_label"])
        src = ch["from_node_label"].astype(str).str.strip()
        dst = ch["to_node_label"].astype(str).str.strip()
        ch = ch[(src != "") & (dst != "") & (src != dst)]
        sampler.update(ch)

    sample = sampler.result()
    for c in CONF:
        for s in SIGNS:
            n = int(((sample["confianza"] == c) & (sample["sentiment"] == s)).sum())
            if n < target:
                print(f"  [WARN] estrato ({c},{s}): solo {n} disponibles (<{target})")

    sample = sample.sample(frac=1, random_state=SEED).reset_index(drop=True)  # mezclar
    sample.insert(0, "id_arista", range(1, len(sample) + 1))
    ctx = [context_window(b, e, CTX_CHARS) for b, e in zip(sample["body"], sample["evidencia"])]
    sample["contexto"] = [c for c, _ in ctx]
    found = sum(f for _, f in ctx)

    _write_xlsx(sample, Path(args.out))

    print(f"\n[OK] Planilla: {args.out}  ({len(sample)} aristas)")
    print(f"Filas leídas (tras filtros): {sampler.n_seen:,}")
    print(f"Contexto centrado en la evidencia: {found}/{len(sample)} "
          "(el resto muestra el inicio del artículo)")
    print("Distribución por estrato:")
    print(sample.groupby(["confianza", "sentiment"], observed=True).size().to_string())
    years = pd.to_datetime(sample["publish_date"], errors="coerce").dt.year
    print("Distribución por año:", years.value_counts().sort_index().to_dict())


def _write_xlsx(df: pd.DataFrame, out: Path) -> None:
    from openpyxl import Workbook
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    ws = wb.active
    ws.title = "codificar"

    headers = ["id", "fecha", "actor_origen", "actor_destino", "titulo",
               "evidencia (cita textual)", "contexto (en torno a la evidencia)",
               "signo_humano", "notas"]
    ws.append(headers)
    for _, r in df.iterrows():
        ws.append([r["id_arista"], str(r["publish_date"])[:10],
                   r["from_node_label"], r["to_node_label"], r["title"],
                   r["evidencia"], r["contexto"], "", ""])

    # Lista desplegable en la columna signo_humano (H)
    dv = DataValidation(
        type="list",
        formula1='"positive,negative,neutral,no_relacion"',
        allow_blank=True, showDropDown=False,
    )
    dv.prompt = "Signo de la relación SEGÚN EL TEXTO (no según el LLM)"
    dv.promptTitle = "Codificación ciega"
    dv.error = "Elegí: positive / negative / neutral / no_relacion"
    ws.add_data_validation(dv)
    dv.add(f"H2:H{len(df) + 1}")

    for col, w in {"A": 5, "B": 11, "C": 22, "D": 22, "E": 38,
                   "F": 55, "G": 70, "H": 14, "I": 26}.items():
        ws.column_dimensions[col].width = w
    ws.freeze_panes = "A2"

    # Hoja OCULTA con la asignación del LLM (no la ve el anotador)
    hidden = wb.create_sheet("_llm_oculto")
    hidden.append(["id_arista", "sentiment_llm", "confianza", "descripcion_llm"])
    for _, r in df.iterrows():
        hidden.append([r["id_arista"], r["sentiment"], r["confianza"], r["descripcion"]])
    hidden.sheet_state = "hidden"

    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)


if __name__ == "__main__":
    main()
