# Signed Cleavage: Chile 2014–2026

**Formalizing cleavage in signed networks: a spectral analytical layer to measure political polarization (Chile, 2014–2026)**

MSc thesis in Data Science, Universidad Adolfo Ibáñez (2026).
Author: Benjamín Palacios Santana. Supervisors: Martín Ríos-Wilson, Naim Bro.

The thesis document is written in Spanish (`thesis/`); code, data notes and this README are in English.
The compiled PDF and the defense slides are attached to the [latest release](../../releases/latest).

> **Note:** the PDF as submitted (v1.0) gives `bpalas/tesis-msc-datascience` as the code repository. The public code, data and results are in this repository.

## Abstract

Common polarization indices return a scalar: they do not say what the axis of conflict is, who is on each side, or which topics it orders, and their value depends on the volume of data in each period. This thesis proposes a **computable definition of cleavage** in signed networks extracted from text: a bipartition of actors that is *antagonistic*, *aligned* (it orders conflicts across topics), *persistent*, and *anchored* in political blocs, each clause tested against its own null model. The model splits actors into two blocs and a neutral set with the PCD detector (the neutral actors with enough ties formally define a **dividing line**) and reduces the conflict to one dimension by projecting on the dominant eigenvector of the network.

As a case, the Chilean political elite is analyzed in about 64,000 news articles (2014–2026), from which 284,962 signed interactions are aggregated into 25 semi-annual networks. The result is consistent with a **persistent, anchored** elite cleavage: the bipartition is more antagonistic than chance in 23 of 25 semesters, 84% of the most involved actors keep their side between semesters (56% by chance), with no detectable reorientation at the 2019 social uprising, and the axis orders all fifteen macro-topics above chance (Align_T of 0.73 vs. 0.54).

![Polarization over time](figures/fig1_pol_temporal.png)

## Repository layout

```
.
├── src/signed_cleavage/   Python package
│   ├── data/              corpus loader
│   ├── graph/             signed snapshot builder (semi-annual, by topic)
│   ├── detectors/         PCD, Eigensign, SPONGE
│   ├── metrics/           structural metrics, Align_T, temporal stability
│   ├── core/              polarizing core and node roles (p, p_norm)
│   ├── validation/        sign-extraction scoring against the gold standard
│   ├── swarm/             extraction-prompt optimizer (Gemini)
│   └── paths.py           single source of paths
├── run.py                 five-stage pipeline orchestrator
├── scripts/               analyses and figures behind every number in the thesis
├── tests/                 unit and end-to-end tests
├── config/                pipeline configuration
├── results/               versioned outputs backing the thesis tables
├── figures/               final figures
├── gold_standard/         validation report and metrics
├── data/                  aggregated signed network, a small sample and data documentation
├── maths/                 formal derivations (source of truth for the formulas)
├── thesis/                LaTeX source of the thesis (Spanish)
└── slides/                defense slides (Spanish)
```

## Quickstart

Python 3.11 to 3.13. The pinned dependencies do not install on Python 3.14.

```bash
pip install -r requirements.txt
pip install -e . --no-deps
python -m pytest
```

The test suite runs end to end on `data/sample/network_sample.csv` and does not need the full corpus. Tests that need the gold standard are skipped when it is absent.

Run the pipeline on the sample without touching `results/`:

```bash
python run.py --edges data/sample/network_sample.csv --results-dir results_sample
```

| Stage | What it does | Output |
|---|---|---|
| 0 | Load the aggregated network | none |
| 1 | PCD and Eigensign per snapshot, structural metrics | `stage1_detection/` |
| 2 | Polarizing core: p(i), null model, node roles | `stage2_nucleus/` |
| 3 | Align_T per macro-topic with null model | `stage3_*.csv` |
| 4 | Stability: correlation of the dominant eigenvector, D_eff | `stage4_*.csv` |

## Reproducing the thesis

`python scripts/rerun_all.py` regenerates every result and figure from `data/mart/signed_network.parquet` (about 4 hours on 12 threads; the extraction-error analysis takes half of it). Each script in `scripts/` writes the CSV in `results/` that backs one table or figure; its docstring names the table.

Pre-registered parameters, fixed before looking at the data: `alpha=1.0`, `beta=0.01`, `n_restarts=10`, `n_perm=1000`, `k_threshold=1.0`, `seed=42`.

## Data

The published data is the aggregated signed network, `data/mart/signed_network.parquet`. Each row is one pair of actors in one semester and one macro-topic:

| Column | Content |
|---|---|
| `actor_1`, `actor_2` | Actor names, in alphabetical order (the network is undirected) |
| `semester` | `2014-H1` to `2026-H1` |
| `macro_topic` | One of 17 topic groups |
| `n_pos`, `n_neg` | Number of positive and negative interactions |

It has 155,155 rows that add up to the 284,962 interactions of the thesis. The interactions were extracted with a language model from Chilean news articles, following Bro (2025). The repository does not distribute article text, the individual interactions (dates, free-text topics) or the gold standard v5 used for validation (IMFD license). `data/README.md` and `data/MANIFEST.md` describe every input and how it was built.

The thesis as submitted (v1.0) cites `stage0_clean.parquet`, the interaction-level table. The aggregated network replaces it and rebuilds the same semi-annual and topic networks. A full rerun from it gives the same headline figures. The files in `results/` are the ones behind the thesis tables: analyses that draw random signs over the interactions (Align_T null models, extraction error) differ slightly when rerun, because the row order changes, without changing any conclusion. `subgraph_benchmark_temporal.csv`, which the thesis does not cite, was regenerated because it used an outdated topic mapping.

On Windows, set `PYTHONIOENCODING=utf-8` if a script raises `UnicodeEncodeError`.

## Citation

See `CITATION.cff`, or:

> Palacios Santana, B. (2026). *Formalización del clivaje en redes signadas: una capa analítica espectral para medir la polarización política (Chile, 2014–2026)* [MSc thesis, Universidad Adolfo Ibáñez].

## License

Code: MIT (`LICENSE`). Thesis text, figures and slides (`thesis/`, `slides/`, `figures/`): CC BY 4.0 (`LICENSE-CC-BY-4.0.md`).
