# MANIFEST: data provenance

Record of the project's data artifacts: what is versioned, what is not, and the
checksums to verify integrity and reproducibility. The raw file (2 GB) is not
versioned (size and IMFD license); reproducibility of the results rests on the
**clean parquet** and the **sample**, both versioned.

## Data chain

```
edgelist_grande_full.csv  ──(stage 0: cleaning and filtering)──►  stage0_clean.parquet  ──(stages 1-4)──►  results
   (raw, 2 GB, not versioned)                                       (4.5 MB, versioned)
```

## Artifacts

### 1. Raw file: `edgelist_grande_full` (not versioned)
- **Format:** csc-2026 (columns: `from_node_label, to_node_label, sentiment, tema_local, publish_date, confianza, body, ...`).
- **Source:** IMFD corpus (Event Registry, about 64,000 articles, 2014–2026), csc-2026 pipeline. Relations extracted with `gpt-4.1-mini` through the batch API (see Appendix A of the thesis). The method follows Bro (2025).
- **Snapshot:** March 2026.
- **Extraction:** `gpt-4.1-mini-2025-04-14` (batches from 16 to 21 March 2026, default API temperature); prompt `extraction_prompt_v3_final.txt`, SHA-256 `4e5db4fbc7ac3c93a745b7c650ee045707163407e017299f94736debe67e1768` (kept in the source repository, not versioned here).
- **Extraction validation** (needs the raw file and the gold standard; not part of `rerun_all.py`): `python scripts/validation/validate_inherited.py --raw <edgelist_grande_full.csv> --gold-dir <gold_standard_v5>/data`.
- **Counts (computed on 30 November 2026 from the CSV):** 350,153 rows; 347,401 with
  `alta`/`media` (high/medium) confidence; 21,401 distinct actor labels. After stage 0:
  289,805 interactions and 18,567 labels; aggregated network with at least 3
  interactions per pair: 2,262 actors. (Bro et al. report 300,745 and 2,187: a
  different version or counting rule; the thesis uses the counts in this file.)
- **Sizes:** CSV `2,082,933,740` B (about 2.0 GB); ZIP `206,596,569` B (about 198 MB).
- **SHA-256 (zip):** `da1afcb9687268a5740b901259c77004781c7e553d9decd19250628d59fe03d4`
- **Verifying the CSV:** `sha256sum edgelist_grande_full.csv` (the CSV hash is omitted here for cost; use the zip hash to check the download).
- **How to obtain it:** export of the Bro et al. project and the IMFD BigQuery database. Not publicly redistributable (source license).

### 2. Canonical parquet: `results/stage0_clean.parquet` (versioned)
- Output of **stage 0** (filter to `alta`/`media` confidence, drop neutral edges and self-loops) plus **name normalization** (`scripts/normalize_stage0.py`, `signed_cleavage.data.loader.normalize_actor_names`).
- **It is the actual input of stages 1–4.** With it, every result in the thesis can be reproduced without the raw file.
- **Interaction counts along the chain:** 350,153 extracted → 347,401 with `alta`/`media` confidence → 289,805 after dropping neutral edges and self-loops (stage 0, 30 Nov) → 285,311 after the first name normalization (endpoints without letters, and self-loops created by merging spellings) → 285,243 after dropping null strings ("nan", "none"; 9 Dec) → **284,962** after merging spellings that differ by hyphen, apostrophe or space and dropping 281 interactions with extraction markers ("no node", "desconocido", labels with underscores; 9 Dec). This is the figure in the thesis.
- **Actors:** 17,607 distinct labels; aggregated network (pairs with at least 3 interactions): 2,209 actors.
- **Size:** `4,542,357` B (about 4.5 MB).
- **SHA-256 (version of 9 December 2026):** `0837c68efd343065439eee934654fca5a050b3177d0794e7da5bb960f308cdbf`

### 3. End-to-end sample: `data/sample/edgelist_sample.csv` (versioned)
- Small subset to run the **full pipeline (stages 0–4)** end to end in seconds (integration test and onboarding).
- **Coverage:** 2019-H1 to 2021-H2 (a dense period: the social uprising and the constitutional process).
- **Rows:** 19,998 edges plus header; **1.68 MB**.
- **SHA-256 (as stored in git, LF line endings):** `68cc02baa090aa56ac33e01c26fdc4e8c9663c1e27e37742355fd5177175f218`
- **How it is built:** `python scripts/make_sample.py --raw <path_to_raw>` (sampling stratified by semester, `seed=42`). It is a convenience sample, **not** statistically representative.

### 4. Topic mapping: `results/topic_macro_mapping.csv` (versioned)
- Static input: maps each raw `tema_local` (free text from the LLM) to one of 16 macro-topics. Needed for stage 3 (Align_T).

## Quick check

```bash
# integrity of the versioned sample
git show HEAD:data/sample/edgelist_sample.csv | sha256sum
# -> 68cc02baa090aa56ac33e01c26fdc4e8c9663c1e27e37742355fd5177175f218

# run the full pipeline on the sample (does not overwrite results/)
python run.py --edges data/sample/edgelist_sample.csv --results-dir results_sample
```
