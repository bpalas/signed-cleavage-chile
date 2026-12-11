"""
scripts/validation/validate_inherited.py
========================================
Valida la extracción HEREDADA (Bro et al., gpt-4.1-mini; la que genera las
aristas analizadas en la tesis) contra el gold multi-juez v5, Pilot 1.

Motivo (peer review 2026-11-22, crítico C3): el Apéndice 03 validaba una
re-extracción con el prompt v3 de la tesis, no la extracción efectivamente
usada. Aquí se recuperan del edgelist crudo las relaciones heredadas de los
mismos artículos del gold (emparejados por título normalizado + fecha) y se
puntúan con el mismo scoring (signed_cleavage.validation.scoring).

Se reportan dos alcances:
  - todas las aristas heredadas del artículo
  - solo confianza alta/media (el filtro que usa la tesis)

Revisión 2026-12-10 (PR-03-precision-extraccion, PR-AC-recall-global): además
de la definición original (par dirigido, último duplicado gana) se guardan en
`variants` las seis combinaciones dirigido/no dirigido × dup last/majority/
multiset (ver signed_cleavage.validation.scoring), con los FP separados en no
reconciliables y reconciliados sin gold, la base de 83 artículos y la de los
cubiertos, y en `intervals` los IC de Wilson y Clopper–Pearson de la exactitud
de polaridad y las cotas del error de signo con 0 inversiones.

Uso (desde la raíz del repo):
  python scripts/validation/validate_inherited.py --raw "data/raw/edgelist_grande_full.csv" [--gold-dir <gold_standard_v5/data>]
Salida: gold_standard/validation_inherited_metrics.json
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

from pathlib import Path

from signed_cleavage.paths import EXPERIMENTS_DIR, GOLD_V5_DATA
from signed_cleavage.validation import gold_io as gio
from signed_cleavage.validation.intervals import binomial_ci, zero_event_upper
from signed_cleavage.validation.scoring import (DUP_MODES, match_article, match_detail,
                                      normalize, polarity_pairs, recovery_by_pair,
                                      score_corpus)

OUT = EXPERIMENTS_DIR / "gold_standard" / "validation_inherited_metrics.json"
COLS = ["publish_date", "title", "from_node_label", "to_node_label",
        "sentiment", "confianza"]


def _key(title, date) -> tuple:
    return normalize(str(title)), str(date)[:10]


def load_inherited(raw: str, keys: set) -> pd.DataFrame:
    parts = []
    for chunk in pd.read_csv(raw, usecols=COLS, chunksize=200_000,
                             dtype=str, keep_default_na=False):
        k = [(normalize(t), d[:10]) for t, d in zip(chunk["title"], chunk["publish_date"])]
        mask = [x in keys for x in k]
        if any(mask):
            sub = chunk[mask].copy()
            sub["key"] = [x for x, m in zip(k, mask) if m]
            parts.append(sub)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLS + ["key"])


def score(inh: pd.DataFrame, key2aid: dict, gold: dict, unions: dict) -> dict:
    per_article, sign_ok, sign_n = [], 0, 0
    by_aid = {aid: [] for aid in gold}
    for _, r in inh.iterrows():
        aid = key2aid.get(r["key"])
        if aid in by_aid:
            by_aid[aid].append({"from": r["from_node_label"], "to": r["to_node_label"],
                                "sentiment": str(r["sentiment"]).strip().lower()})
    covered = [aid for aid, e in by_aid.items() if e]
    conf = {}
    for aid in gold:
        res = match_article(by_aid[aid], gold[aid], unions.get(aid, {}))
        per_article.append(res)
        for gp, ep in polarity_pairs(by_aid[aid], gold[aid], unions.get(aid, {})):
            conf[f"{gp}->{ep}"] = conf.get(f"{gp}->{ep}", 0) + 1
    m = score_corpus(per_article)
    m["n_articles_with_inherited_edges"] = len(covered)
    # Recall restringido a los artículos donde la extracción heredada emitió algo
    cov = [r for aid, r in zip(gold, per_article) if aid in covered]
    m["covered"] = score_corpus(cov)
    m["confusion"] = conf
    valenced = {k: v for k, v in conf.items()
                if k.split("->")[0] in ("positive", "negative")
                and k.split("->")[1] in ("positive", "negative")}
    m["sign_n"] = sum(valenced.values())
    m["sign_ok"] = sum(v for k, v in valenced.items()
                       if k.split("->")[0] == k.split("->")[1])
    # Sesgo de cobertura (re-review N7): recall por tipo de par en artículos cubiertos
    rec = []
    for aid in covered:
        rec += recovery_by_pair(by_aid[aid], gold[aid], unions.get(aid, {}))
    def _cls(a, b):
        n = (a == "roster_actor") + (b == "roster_actor")
        return {2: "ambos_roster", 1: "uno_roster", 0: "ninguno_roster"}[n]
    by = {}
    for a, b, ok in rec:
        c = _cls(a, b)
        by.setdefault(c, [0, 0])
        by[c][0] += int(ok)
        by[c][1] += 1
    m["recall_by_pair_type"] = {c: {"recovered": v[0], "gold": v[1],
                                    "recall": round(v[0] / v[1], 3) if v[1] else None}
                                for c, v in by.items()}
    m["variants"] = variants(by_aid, gold, unions, covered)
    return m


def _sign(conf: dict) -> tuple[int, int]:
    val = {k: v for k, v in conf.items()
           if k.split("->")[0] in ("positive", "negative")
           and k.split("->")[1] in ("positive", "negative")}
    return (sum(v for k, v in val.items() if k.split("->")[0] == k.split("->")[1]),
            sum(val.values()))


def variants(by_aid: dict, gold: dict, unions: dict, covered: list) -> dict:
    """Dirigido/no dirigido × dup, sobre los 83 artículos y sobre los cubiertos."""
    out = {}
    for directed in (True, False):
        for dup in DUP_MODES:
            per, conf = {}, {}
            for aid in gold:
                d = match_detail(by_aid[aid], gold[aid], unions.get(aid, {}),
                                 directed=directed, dup=dup)
                for gp, ep in d.pop("pairs"):
                    conf[f"{gp}->{ep}"] = conf.get(f"{gp}->{ep}", 0) + 1
                d.pop("unmatched_emitted")
                per[aid] = d
            m = score_corpus(list(per.values()))
            m["covered"] = score_corpus([per[a] for a in covered])
            m["confusion"] = conf
            m["sign_ok"], m["sign_n"] = _sign(conf)
            out[f"{'dirigido' if directed else 'no_dirigido'}_{dup}"] = m
    return out


def intervals(m: dict) -> dict:
    return {"polarity_accuracy": binomial_ci(m["polarity_correct"], m["polarity_total"]),
            "sign_error_zero_events": (zero_event_upper(m["sign_n"])
                                       if m["sign_ok"] == m["sign_n"] else None)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--gold-dir", default=str(GOLD_V5_DATA),
                    help="carpeta data/ del gold v5 (default: signed_cleavage.paths.GOLD_V5_DATA)")
    args = ap.parse_args()
    gdir = Path(args.gold_dir)

    arts = gio.load_articles(gdir)
    gold = gio.gold_by_article(pilot=1, gold_dir=gdir)
    unions = gio.load_unions_by_article(gdir)
    arts = arts[arts["article_id"].isin(gold)]
    key2aid = {_key(t, d): aid for aid, t, d in
               zip(arts["article_id"], arts["title"], arts["publish_date"])}
    print(f"Artículos gold Pilot 1: {len(gold)}; con título/fecha: {len(key2aid)}")

    inh = load_inherited(args.raw, set(key2aid))
    print(f"Aristas heredadas recuperadas: {len(inh)} en {inh['key'].nunique()} artículos")
    print("Valores de sentiment:", inh["sentiment"].value_counts().to_dict())
    print("Valores de confianza:", inh["confianza"].value_counts().to_dict())

    out = {
        "all": score(inh, key2aid, gold, unions),
        "alta_media": score(inh[inh["confianza"].str.lower().isin(["alta", "media"])],
                            key2aid, gold, unions),
    }
    for m in out.values():
        m["intervals"] = intervals(m)
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    for k, m in out.items():
        print(f"[{k}] P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} "
              f"pol_acc={m['polarity_accuracy']:.3f} ({m['polarity_correct']}/{m['polarity_total']}) "
              f"arts_con_aristas={m['n_articles_with_inherited_edges']}")
        c = m["covered"]
        print(f"    en artículos cubiertos: P={c['precision']:.3f} R={c['recall']:.3f} "
              f"F1={c['f1']:.3f} | signo +/-: {m['sign_ok']}/{m['sign_n']} | "
              f"confusión: {m['confusion']}")
        print(f"    recall por tipo de par: {m['recall_by_pair_type']}")
        for name, v in m["variants"].items():
            c = v["covered"]
            print(f"    {name:22s} P={v['precision']:.3f} (reconc. {v['precision_reconciled']:.3f}) "
                  f"R83={v['recall']:.3f} R23={c['recall']:.3f} F1_83={v['f1']:.3f} "
                  f"F1_23={c['f1']:.3f} tp={v['tp']} fp={v['fp']} "
                  f"(no reconc. {v['fp_unreconciled']}, sin gold {v['fp_reconciled_no_gold']}) "
                  f"fn83={v['fn']} pol={v['polarity_correct']}/{v['polarity_total']} "
                  f"signo={v['sign_ok']}/{v['sign_n']} sin_evaluar_no_neutral={v['unmatched_non_neutral']}")
        print(f"    IC: {m['intervals']}")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
