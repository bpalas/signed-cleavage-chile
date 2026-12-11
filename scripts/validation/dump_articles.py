import json

from signed_cleavage.validation import gold_io as gio

from signed_cleavage.paths import GOLD_DIR

OUT = GOLD_DIR / "extraction_input"
OUT.mkdir(exist_ok=True)


def main():
    arts = gio.load_articles().set_index("article_id")
    gold = gio.gold_by_article(1)
    ids = [a for a in gold if a in arts.index]
    manifest = []
    for aid in ids:
        row = arts.loc[aid]
        (OUT / f"{aid}.txt").write_text(
            f"TITULO: {row['title']}\n\n{row['body']}", encoding="utf-8"
        )
        manifest.append({"article_id": aid, "period": row["period"],
                         "n_gold": len(gold[aid])})
    (OUT / "_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"volcados {len(ids)} articulos en {OUT}")


if __name__ == "__main__":
    main()
