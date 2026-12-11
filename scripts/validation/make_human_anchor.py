"""
scripts/validation/make_human_anchor.py
=======================================
Ancla humana de la validación (refuerzo anti-circularidad del Ap. C).

Paso 1 (este script, modo --make): arma una planilla con N relaciones del gold
v5 (Pilot 1) entre individuos, estratificadas por la polaridad del gold. Cada
fila trae el título del artículo, los dos actores y la cita de evidencia. La
polaridad del gold queda en una hoja aparte ("clave") para no sesgar al
codificador.

Paso 2 (HUMANO): abrir la hoja "codificar" y llenar `signo_humano` con
  positive | negative | neutral | no_relacion
leyendo solo la evidencia (y el artículo si hace falta). No mirar la hoja "clave".

Paso 3 (modo --score): Cohen's kappa y matriz de confusión humano vs gold
(adjudicado por LLM). Si el acuerdo es alto, el gold LLM es un proxy válido del
juicio humano y la validación del Ap. C deja de ser circular.

Uso:
  python scripts/validation/make_human_anchor.py --make --n 40
  python scripts/validation/make_human_anchor.py --score
Archivo: gold_standard/ancla_humana.xlsx (no versionado: contiene texto del gold)
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from signed_cleavage.paths import EXPERIMENTS_DIR
from signed_cleavage.validation import gold_io as gio

OUT = EXPERIMENTS_DIR / "gold_standard" / "ancla_humana.xlsx"
CLASSES = ["positive", "negative", "neutral", "no_relacion"]


def make(n: int, seed: int) -> None:
    gold = gio.load_gold_relations(pilot=1)
    unions = gio.load_unions_by_article()
    arts = gio.load_articles().set_index("article_id")

    def name(aid, uid):
        u = unions.get(aid, {}).get(uid, {})
        return (u.get("canonical_names") or [uid])[0], u.get("type")

    rows = []
    for _, r in gold.iterrows():
        a, ta = name(r["article_id"], r["u_from"])
        b, tb = name(r["article_id"], r["u_to"])
        if {ta, tb} <= {"roster_actor", "non_roster_actor"} and isinstance(r["evidence_quote"], str):
            rows.append({"article_id": r["article_id"],
                         "titulo": arts.loc[r["article_id"], "title"] if r["article_id"] in arts.index else "",
                         "actor_origen": a, "actor_destino": b,
                         "evidencia": r["evidence_quote"], "polaridad_gold": r["polarity"]})
    df = pd.DataFrame(rows)
    per = max(1, n // df["polaridad_gold"].nunique())
    sample = (df.groupby("polaridad_gold", group_keys=False)
                .apply(lambda g: g.sample(min(per, len(g)), random_state=seed))
                .sample(frac=1, random_state=seed).reset_index(drop=True))
    sample.insert(0, "id", range(1, len(sample) + 1))
    cod = sample[["id", "titulo", "actor_origen", "actor_destino", "evidencia"]].copy()
    cod["signo_humano"] = ""
    cod["comentario"] = ""
    with pd.ExcelWriter(OUT) as w:
        cod.to_excel(w, sheet_name="codificar", index=False)
        sample[["id", "article_id", "polaridad_gold"]].to_excel(w, sheet_name="clave", index=False)
        pd.DataFrame({"instrucciones": [
            "Para cada fila, decide la relación de actor_origen hacia actor_destino según la evidencia.",
            "Valores: positive (apoyo, alianza, defensa), negative (crítica, ataque, oposición),",
            "neutral (relación sin valencia clara), no_relacion (la cita no muestra relación entre ellos).",
            "No mires la hoja 'clave' hasta terminar."]}).to_excel(w, sheet_name="instrucciones", index=False)
    print(f"Planilla: {OUT} ({len(sample)} relaciones; por clase: "
          f"{sample['polaridad_gold'].value_counts().to_dict()})")


def score() -> None:
    from sklearn.metrics import cohen_kappa_score
    cod = pd.read_excel(OUT, sheet_name="codificar")
    key = pd.read_excel(OUT, sheet_name="clave")
    d = cod.merge(key, on="id")
    d = d[d["signo_humano"].isin(CLASSES)]
    if d.empty:
        raise SystemExit("La hoja 'codificar' no tiene valores en signo_humano todavía.")
    print(f"Relaciones codificadas: {len(d)}")
    print(pd.crosstab(d["polaridad_gold"], d["signo_humano"]))
    acc = float((d["polaridad_gold"] == d["signo_humano"]).mean())
    kap = cohen_kappa_score(d["polaridad_gold"], d["signo_humano"])
    val = d[d["polaridad_gold"].isin(["positive", "negative"]) & d["signo_humano"].isin(["positive", "negative"])]
    inv = int((val["polaridad_gold"] != val["signo_humano"]).sum())
    print(f"Acuerdo {acc:.3f} | Cohen kappa {kap:.3f} | inversiones de signo +/-: {inv}/{len(val)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--make", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    if a.make:
        make(a.n, a.seed)
    if a.score:
        score()


if __name__ == "__main__":
    main()
