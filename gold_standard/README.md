# gold_standard: human validation of the LLM extraction

Measures whether the sign that `gpt-4.1-mini` assigned to each relation matches
the judgment of a human reading the same text. It bounds the error of
**layer 1** (extraction), on which every metric in the thesis rests.

## Workflow (3 steps)

The scripts live in `scripts/validation/` and read and write in this folder.
Run from the repository root:

```bash
# 1. Build the coding spreadsheet (stratified sample of the raw file)
python scripts/validation/make_validation_sample.py --raw "data/raw/edgelist_grande_full.csv"
#    -> gold_standard/validation_sample.xlsx   (240 edges: confidence × sign × 40)

# 2. CODE BY HAND (the human part, cannot be automated)
#    Open validation_sample.xlsx, sheet "codificar". For each row, read the
#    evidence and the article context and fill the `signo_humano` column with:
#      positive | negative | neutral | no_relacion
#    Do NOT look at the LLM label (it is in a hidden sheet on purpose).
#    Ideally two people code separately, producing two files.

# 3. Compute the metrics
python scripts/validation/compute_validation_metrics.py --annotated gold_standard/validation_sample.xlsx
#    with two annotators (for inter-annotator kappa):
python scripts/validation/compute_validation_metrics.py --annotated ana1.xlsx --annotated2 ana2.xlsx
```

## What step 3 produces
- **Sign accuracy** (LLM vs. human) with a 95% Wilson interval.
- **Cohen's κ** between LLM and human and, with two annotators, **inter-annotator κ**
  (task reliability: κ > 0.6 substantial, > 0.8 almost perfect).
- **Confusion matrix** (does the LLM confuse + with −? is it biased toward negative?).
- **Accuracy by confidence level** (justifies keeping only `alta` and `media`).
- **False positive rate** (edges the human marks as having no relation).

## Design decisions
- **Stratified** by confidence (`alta`/`media`) × sign (`+`/`−`/`neutral`),
  not purely random: it allows reporting precision by stratum and detecting bias.
- **Blind annotation**: the annotator sees the `evidencia` (verbatim quote) and
  the beginning of the article, not the LLM's `descripcion` or `sentiment`
  (both are in the hidden sheet), to avoid anchoring.
- **`no_relacion`** as an option: it captures the extractor's false positives.
- `seed=42`, reproducible sampling.

## Limitation
If a **single** annotator (the author) codes, there is no inter-annotator κ and
there is bias (the annotator is not blind to the thesis goal). An independent
second coder, even on a subset, strengthens the result considerably. In the
thesis, human coding was left as future work.

> The raw file (2 GB, IMFD license) is not versioned; the generated spreadsheet
> (`validation_sample.xlsx`) is not versioned either, because it contains corpus
> text.
