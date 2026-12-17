# Data

The repository publishes the **aggregated signed network** (`mart/`) and a small
sample of it (`sample/`). The raw edge list and the interaction-level table are
not distributed, because of the license of their source. `MANIFEST.md` has the
full data chain and checksums.

## What the data are

- **Corpus:** Event Registry, about 64,000 Chilean news articles (2014–2026),
  maintained by IMFD in BigQuery.
- **Aggregated signed network:** one row per pair of political actors, semester
  and macro-topic, with the number of positive and negative interactions.
- **External ground truth:** party and coalition of each actor.

## How to obtain the raw data

The raw file (`edgelist_grande_full.csv`, csc-2026 format) comes from the export
of the Bro et al. project and the IMFD BigQuery database. Snapshot used:
**March 2026** (SHA-256 of the zip in `MANIFEST.md`). It cannot be
redistributed publicly under the source license; request it from the project
authors.

## Reproducing the data chain

Reproducing the results **does not require the raw file**: every analysis starts
from `data/mart/signed_network.parquet`.

```bash
# (a) Reproduce the results from the aggregated network
python scripts/rerun_all.py

# (b) Run the full pipeline on the small sample (end-to-end test)
python run.py --edges data/sample/network_sample.csv --results-dir results_sample

# (c) Rebuild the aggregated network, if you have the source files
python run.py --edges data/raw/edgelist_grande_full.csv --stages 0
python scripts/build_mart.py --interactions results/stage0_clean.parquet --topic-mapping results/topic_macro_mapping.csv
```

## Convention

`data/sample/` holds a small subset for tests, built with `scripts/make_sample.py`.
