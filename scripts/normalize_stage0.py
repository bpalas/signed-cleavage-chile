"""
scripts/normalize_stage0.py
===========================
Aplica signed_cleavage.data.loader.normalize_actor_names a los productos de la etapa 0
ya versionados (results/stage0_clean.parquet y stage0_with_macrotopics.parquet),
cuyo edgelist de origen no está en el repositorio.

  - unifica las variantes de tildes de un mismo actor en su grafía más frecuente;
  - descarta las interacciones con un extremo que no es un nombre («0», «7»);
  - descarta los autolazos que aparezcan al unificar;
  - reescribe results/actor_coalitions.csv con la grafía del corpus
    normalizado, para que el cruce por nombre no pierda actores.

Desde este cambio, run.py (stage 0) aplica la misma normalización al cargar el
edgelist, así que una re-extracción produce el mismo resultado.

Uso: python scripts/normalize_stage0.py
"""

from __future__ import annotations

import pandas as pd

from signed_cleavage.data.loader import align_names_to_corpus, normalize_actor_names
from signed_cleavage.paths import RESULTS_DIR as RESULTS


def main() -> None:
    for name in ["stage0_clean", "stage0_with_macrotopics"]:
        path = RESULTS / f"{name}.parquet"
        df = pd.read_parquet(path)
        before_rows = len(df)
        before_actors = pd.concat([df.actor_1, df.actor_2]).nunique()
        out = normalize_actor_names(df)
        out.to_parquet(path, index=False)
        after_actors = pd.concat([out.actor_1, out.actor_2]).nunique()
        print(f"{name}: {before_rows:,} -> {len(out):,} interacciones "
              f"({before_rows - len(out):,} descartadas); actores "
              f"{before_actors:,} -> {after_actors:,}")

    corpus = pd.read_parquet(RESULTS / "stage0_clean.parquet")
    actors = pd.unique(pd.concat([corpus.actor_1, corpus.actor_2]))
    path = RESULTS / "actor_coalitions.csv"
    lab = pd.read_csv(path)
    new = align_names_to_corpus(lab["actor"], actors)
    changed = (new != lab["actor"]).sum()
    lab["actor"] = new
    dup = lab["actor"].duplicated()
    if dup.any():
        print(f"actor_coalitions: {int(dup.sum())} filas duplicadas tras alinear "
              f"(misma persona con dos grafías): {sorted(lab.loc[dup, 'actor'])}")
    lab = lab[~dup]
    lab.to_csv(path, index=False)
    missing = (~lab["actor"].isin(set(actors))).sum()
    print(f"actor_coalitions: {changed} grafías alineadas al corpus; "
          f"{missing} etiquetas sin actor en el corpus")


if __name__ == "__main__":
    main()
