# Data

The **raw** edge list is not versioned (see `.gitignore`), because of its size
(2 GB) and the license of its source. This README, `MANIFEST.md` (checksums and
provenance) and `sample/` (a small subset for tests) are versioned. See
`MANIFEST.md` for the full data chain.

## What the data are

- **Corpus:** Event Registry, about 64,000 Chilean news articles (2014–2026),
  maintained by IMFD in BigQuery.
- **Extracted signed network:** nodes (political actors) and signed edges with
  date and topic.
- **External ground truth:** party and coalition of each actor.

## How to obtain the raw data

The raw file (`edgelist_grande_full.csv`, csc-2026 format) comes from the export
of the Bro et al. project and the IMFD BigQuery database. Snapshot used:
**March 2026** (SHA-256 of the zip in `MANIFEST.md`). It cannot be
redistributed publicly under the source license; request it from the project
authors.

## Reproducing the data chain

Reproducing the results **does not require the raw file**: the canonical input
of stages 1–4 is `results/stage0_clean.parquet` (4.5 MB, versioned).

```bash
# (a) Reproduce the results from the versioned parquet (no raw file needed)
python scripts/rerun_all.py

# (b) Regenerate the parquet from the raw file (stage 0), if you have it
python run.py --edges data/raw/edgelist_grande_full.csv --force-stage 0

# (c) Run the full pipeline on the small sample (end-to-end test)
python run.py --edges data/sample/edgelist_sample.csv --results-dir results_sample
```

## Convention

Small, reproducible subsets for tests go in `data/sample/` (explicitly allowed
in `.gitignore`). The reference sample is built with `scripts/make_sample.py`
(see `MANIFEST.md`).
