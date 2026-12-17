# MANIFEST: data provenance

Record of the project's data artifacts: what is versioned, what is not, and the
checksums to verify integrity. Reproducibility of the results rests on the
**aggregated network** (`data/mart/`), which is versioned.

## Data chain

```
edgelist_grande_full.csv ──(stage 0)──► stage0_clean.parquet ──(build_mart.py)──► signed_network.parquet ──(stages 1-4)──► results
   (raw, not distributed)                (interactions, not distributed)           (aggregated, versioned)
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

### 2. Interaction table: `stage0_clean.parquet` (not distributed)
- Output of **stage 0** (filter to `alta`/`media` confidence, drop neutral edges and self-loops) plus **name normalization** (`scripts/normalize_stage0.py`, `signed_cleavage.data.loader.normalize_actor_names`).
- One row per interaction, with date and free-text topic. The thesis as submitted (v1.0) ran on this table.
- **Interaction counts along the chain:** 350,153 extracted → 347,401 with `alta`/`media` confidence → 289,805 after dropping neutral edges and self-loops (stage 0, 30 Nov) → 285,311 after the first name normalization (endpoints without letters, and self-loops created by merging spellings) → 285,243 after dropping null strings ("nan", "none"; 9 Dec) → **284,962** after merging spellings that differ by hyphen, apostrophe or space and dropping 281 interactions with extraction markers ("no node", "desconocido", labels with underscores; 9 Dec). This is the figure in the thesis.
- **Actors:** 17,607 distinct labels; aggregated network (pairs with at least 3 interactions): 2,209 actors.
- **Size:** `4,542,357` B (about 4.5 MB).
- **SHA-256 (version of 9 December 2026):** `0837c68efd343065439eee934654fca5a050b3177d0794e7da5bb960f308cdbf`

### 3. Topic mapping: `topic_macro_mapping.csv` (not distributed)
- Maps each free-text topic from the language model to a macro-topic by keywords.

### 4. Aggregated network: `data/mart/signed_network.parquet` (versioned)
- **It is the input of stages 1–4 and of every analysis.** Built with `scripts/build_mart.py` from artifacts 2 and 3.
- **Columns:** `actor_1, actor_2, semester, macro_topic, n_pos, n_neg`.
- **Rows:** 155,155, which add up to 284,962 interactions in 25 semesters.
- `macro_topic` separates `no_politico` (sport, culture and entertainment, found by keywords among the unclassified topics). Only `analysis_align_t_extra.py` uses it; the other analyses count it as `otro`.
- **SHA-256:** `75b6a8943efa39afcfea69e93ad926ca71c3815b8a91f08a66f9e5f2c437be35`

### 5. End-to-end sample: `data/sample/network_sample.csv` (versioned)
- Pairs of the aggregated network with at least 3 interactions in a semester, 2019-H1 to 2021-H2. It is **not** statistically representative.
- **Rows:** 13,866. Built with `python scripts/make_sample.py`.
- **SHA-256 (LF line endings):** `3a90b4e25f5f46f908f904e7fccfef5b67e6a3292fdb0e0c42dbe419ef9c662b`

## Quick check

```bash
# integrity of the aggregated network
sha256sum data/mart/signed_network.parquet
# -> 75b6a8943efa39afcfea69e93ad926ca71c3815b8a91f08a66f9e5f2c437be35

# run the full pipeline on the sample (does not overwrite results/)
python run.py --edges data/sample/network_sample.csv --results-dir results_sample
```
