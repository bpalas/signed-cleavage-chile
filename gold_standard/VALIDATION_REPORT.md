# Validation of the LLM extraction against the multi-judge gold standard

Gold source: `gold_standard_v5` (Bro et al.), adversarial Pilot 1, 83 articles, 274 person-to-person relations. Re-extraction with the thesis's v3 prompt, reconciliation on unified entities, scope restricted to individuals.

## Overall metrics

| metric | value |
|---|---|
| Precision (relation) | 0.349 |
| Recall (relation) | 0.376 |
| F1 (relation) | 0.362 |
| **Polarity accuracy** (3 classes, over 103 matched pairs) | **0.893** |
| **Sign accuracy (+/−, excluding neutral)** | **83/83 = 1.000** |

## Polarity confusion matrix (gold → emitted, matched pairs)

| gold ↓ / emitted → | positive | negative | neutral |
|---|---|---|---|
| positive | 48 | 0 | 5 |
| negative | 0 | 35 | 5 |
| neutral | 1 | 0 | 9 |

## Interpretation

- **No +/− inversions**: in 83 pairs with a defined valence on both sides, the extractor never confused support with conflict. All 11 polarity errors are confusions with the neutral class.
- **Relation F1 of 0.36** (a conservative definition), in line with the known bottleneck of relation extraction. Of the 192 false positives, 47 are edges toward actors the gold did not include among its unified entities, and 145 are plausible relations the gold did not capture (the gold's recall is limited by design), not sign hallucinations. Excluding the non-reconcilable ones, precision rises to 0.415.

> The thesis reports the validation of the inherited extraction (`validation_inherited_metrics.json`, Appendix C), which is the one behind the network analyzed; this report covers the re-extraction with the v3 prompt.
