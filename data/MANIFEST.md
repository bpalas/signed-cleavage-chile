# MANIFEST — trazabilidad de datos

Registro de los artefactos de datos del proyecto: qué se versiona, qué no, y
los checksums para verificar integridad/reproducibilidad. El crudo (2 GB) no se
versiona (tamaño + licencia IMFD); lo que da reproducibilidad de los resultados
es el **parquet limpio** + el **sample**, ambos versionados.

## Cadena de datos

```
edgelist_grande_full.csv  ──(stage 0: limpieza/filtrado)──►  stage0_clean.parquet  ──(stages 1-4)──►  resultados
   (crudo, 2 GB, NO versionado)                                 (4.5 MB, versionado)
```

## Artefactos

### 1. Crudo — `edgelist_grande_full` (NO versionado)
- **Formato:** csc-2026 (columnas: `from_node_label, to_node_label, sentiment, tema_local, publish_date, confianza, body, ...`).
- **Fuente:** corpus IMFD (Event Registry, ~64.000 notas, 2014–2026), pipeline csc-2026. Extracción de relaciones con `gpt-4.1-mini` (API de lotes; ver Apéndice A de la tesis). El método sigue a Bro et al.\ (2025).
- **Snapshot:** marzo 2026.
- **Extracción:** `gpt-4.1-mini-2025-04-14` (lotes del 16 al 21-03-2026, temperatura por defecto de la API); prompt `extraction_prompt_v3_final.txt`, SHA-256 `4e5db4fbc7ac3c93a745b7c650ee045707163407e017299f94736debe67e1768` (repositorio de origen, no versionado aquí).
- **Validación de la extracción** (requiere crudo y gold, fuera de `rerun_all.py`): `python scripts/validation/validate_inherited.py --raw <edgelist_grande_full.csv> --gold-dir <gold_standard_v5>/data`.
- **Conteos (calculados 2026-11-30 sobre el CSV):** 350 153 filas; 347 401 con
  confianza `alta`/`media`; 21 401 etiquetas de actor distintas. Tras stage 0:
  289 805 interacciones y 18 567 etiquetas; red agregada con ≥3 interacciones por
  par: 2 262 actores. (Bro et al. 2026 reportan 300 745 / 2 187: otra versión o
  criterio de conteo; la tesis usa los conteos de este archivo.)
- **Tamaños:** CSV `2 082 933 740` B (≈2.0 GB) · ZIP `206 596 569` B (≈198 MB).
- **SHA-256 (zip):** `da1afcb9687268a5740b901259c77004781c7e553d9decd19250628d59fe03d4`
- **Verificar el CSV:** `sha256sum edgelist_grande_full.csv` (se omite el hash del CSV aquí por costo; usar el del zip como referencia de integridad de la descarga).
- **Cómo obtenerlo:** export del proyecto Bro et al. / consulta BigQuery IMFD. No redistribuible públicamente (licencia de la fuente).

### 2. Parquet canónico — `results/stage0_clean.parquet` (versionado)
- Salida del **stage 0** (filtro de confianza `alta`/`media`, descarte de neutrales y self-loops) más la **normalización de nombres** (`scripts/normalize_stage0.py`, `signed_cleavage.data.loader.normalize_actor_names`).
- **Es el input real de los stages 1–4.** Quien lo tenga reproduce todos los resultados de la tesis sin el crudo.
- **Flujo de conteos (interacciones):** 350 153 extraídas → 347 401 con confianza `alta`/`media` → 289 805 tras descartar neutrales y autolazos (stage 0, 30 nov) → 285 311 tras la primera normalización de nombres (extremos sin letras y autolazos que resultan de unificar grafías) → 285 243 tras descartar nulos en texto («nan», «none»; 9 dic) → **284 962** tras unificar grafías con guion, apóstrofe o espacio y descartar 281 interacciones con marcadores de la extracción («no node», «desconocido», etiquetas con guion bajo; 9 dic). Es la cifra de la tesis.
- **Actores:** 17 607 etiquetas distintas; red agregada (pares con ≥3 interacciones): 2 209 actores.
- **Tamaño:** `4 542 357` B (≈4.5 MB).
- **SHA-256 (versión del 9 dic 2026, commit 046050f):** `0837c68efd343065439eee934654fca5a050b3177d0794e7da5bb960f308cdbf`

### 3. Sample E2E — `data/sample/edgelist_sample.csv` (versionado)
- Subconjunto chico para correr el pipeline **completo (0–4)** end-to-end en segundos (test de integración + onboarding).
- **Cobertura:** 2019-H1 … 2021-H2 (periodo denso: estallido + proceso constituyente).
- **Filas:** 19 998 aristas (+ header) · **1.68 MB**.
- **SHA-256:** `e40e0a75b2a30923f1ba0f0bf6d637f0011d745655a07126c674bf574eb4e6f8`
- **Cómo se genera:** `python scripts/make_sample.py --raw <ruta_al_crudo>` (muestreo estratificado por semestre, `seed=42`). Es un sample de conveniencia, **no** estadísticamente representativo.

### 4. Mapeo temático — `results/topic_macro_mapping.csv` (versionado)
- Input estático: mapea cada `tema_local` crudo (texto libre del LLM) a uno de 16 macro-temas. Necesario para el stage 3 (Align_T).

## Verificación rápida

```bash
# integridad del sample versionado
sha256sum data/sample/edgelist_sample.csv
# -> e40e0a75b2a30923f1ba0f0bf6d637f0011d745655a07126c674bf574eb4e6f8

# correr el pipeline completo sobre el sample (no pisa results/)
cd experiments
python run.py --edges ../data/sample/edgelist_sample.csv --results-dir results_sample
```
