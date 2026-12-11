from __future__ import annotations

import argparse
import json
from pathlib import Path

from signed_cleavage.validation import gold_io as gio
from signed_cleavage.paths import GOLD_DIR
from signed_cleavage.validation.scoring import match_article, score_corpus

EXTRACTED = GOLD_DIR / "extracted"


def run(extracted_dir: Path = EXTRACTED, pilot: int = 1) -> dict:
    unions = gio.load_unions_by_article()
    gold = gio.gold_by_article(pilot)
    per_article = []
    detail = []
    for f in sorted(extracted_dir.glob("*.json")):
        aid = f.stem
        if aid not in gold:
            continue
        emitted = json.loads(f.read_text(encoding="utf-8-sig")).get("edges", [])
        r = match_article(emitted, gold[aid], unions.get(aid, {}))
        per_article.append(r)
        detail.append({"article_id": aid, **r})
    m = score_corpus(per_article)
    m["detail"] = detail
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extracted", default=str(EXTRACTED))
    ap.add_argument("--pilot", type=int, default=1)
    args = ap.parse_args()
    m = run(Path(args.extracted), args.pilot)
    summary = {k: v for k, v in m.items() if k != "detail"}
    print(json.dumps(summary, indent=2))
    print(f"\nP={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} "
          f"polarity_acc={m['polarity_accuracy']:.3f} "
          f"(sobre {m['polarity_total']} pares emparejados, {m['n_articles']} articulos)")


if __name__ == "__main__":
    main()
